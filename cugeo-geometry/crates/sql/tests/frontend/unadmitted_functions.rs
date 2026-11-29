// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A call to a function, aggregate or operator that the pinned reference
//! defines for its argument types, but that the catalog does not admit, is a
//! missing capability (`UnadmittedFunction`). A call the reference rejects
//! keeps its error: no overload of the name accepts the arguments, or no
//! such name (`UndefinedFunction`, 42883), no unique best overload
//! (`AmbiguousFunction`, 42725), a call form the routine kind does not take
//! (`InvalidAggregate` for 42809, `Unsupported` for 0A000). An admitted
//! call the frontend cannot resolve takes the reference's 42883 or 42725
//! where the reference rejects it, and neither where it resolves it. The cases come from the reference probes of
//! `tests/fixtures/reference-catalog`.
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

/// `probes(id, b, g)`: `b` is a nullable bytea column, `g` a nullable XY
/// geometry column with SRID 0.
fn catalog() -> SqlCatalog {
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
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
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

fn code(sql: &str, catalog: &SqlCatalog) -> Result<(), SqlCode> {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => Ok(()),
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => Err(d.code),
    }
}

/// The probe's function or operator name, and whether it is an operator:
/// `b OPERATOR(schema.name) g`, `(left name right)`, whose left operand may
/// be a parenthesized operator expression, or `name(arguments)`.
fn name(call: &str) -> (&str, bool) {
    if let Some((_, rest)) = call.split_once(" OPERATOR(") {
        let operator = rest.split_once(')').unwrap().0;
        return (operator.rsplit_once('.').unwrap().1, true);
    }
    let Some(expression) = call.strip_prefix('(') else {
        return (call.split_once('(').unwrap().0, false);
    };
    let rest = if expression.starts_with('(') {
        let mut depth = 0;
        let close = expression
            .find(|c: char| {
                depth += match c {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                };
                depth == 0
            })
            .unwrap();
        &expression[close + 1..]
    } else {
        expression
    };
    let operator = rest
        .split(' ')
        .find(|token| !token.is_empty() && !token.contains(char::is_alphanumeric))
        .unwrap();
    (operator, true)
}

/// The types the probe names: of its typed NULL values, `NULL::<type>`,
/// and of its casts, `AS <type>`. A type name is lowercase and may hold
/// spaces; the uppercase keyword after it (`IS`, `AND`) ends it.
fn named_types(call: &str) -> impl Iterator<Item = &str> {
    ["NULL::", " AS "].into_iter().flat_map(move |marker| {
        call.split(marker).skip(1).map(|rest| {
            let end = rest
                .find(|c: char| {
                    !c.is_ascii_lowercase() && !c.is_ascii_digit() && !matches!(c, ' ' | '"' | '_')
                })
                .unwrap_or(rest.len());
            rest[..end].trim_end()
        })
    })
}

/// A reference probe: the SQL it runs as, the SQLSTATE the reference
/// raised for it (`None` when it resolved), and the construct it probes,
/// when it is one.
struct Probe {
    sql: String,
    sqlstate: Option<String>,
    construct: Option<String>,
}

/// The SQL of `call` in the probe `form`, as the generator renders it:
/// DISTINCT and ORDER BY (by the first argument) inside the argument list,
/// FILTER (WHERE true) and OVER () after it.
fn expression(call: &str, form: Option<&str>) -> String {
    let Some(form) = form else {
        return call.to_owned();
    };
    let (name, arguments) = call.strip_suffix(')').unwrap().split_once('(').unwrap();
    let mut arguments = arguments.to_owned();
    if form.contains("DISTINCT") {
        arguments = format!("DISTINCT {arguments}");
    }
    if form.contains("ORDER BY") {
        let first = arguments.split(", ").next().unwrap().to_owned();
        arguments = format!("{arguments} ORDER BY {first}");
    }
    let mut rendered = format!("{name}({arguments})");
    if form.contains("FILTER") {
        rendered.push_str(" FILTER (WHERE true)");
    }
    if form.starts_with("WITHIN GROUP") {
        let ordering = if form == "WITHIN GROUP ERROR" {
            "nosuch"
        } else {
            arguments.split(", ").next().unwrap()
        };
        rendered.push_str(&format!(" WITHIN GROUP (ORDER BY {})", ordering));
    }
    if form.contains("OVER") {
        rendered.push_str(" OVER ()");
    }
    rendered
}

/// The probes whose typed NULL arguments the frontend represents (for the
/// operand family, whose types the catalog declares), with whether the
/// catalog admits their function or operator name (`false` for a
/// construct).
fn probes(catalog: &SqlCatalog) -> Vec<(Probe, bool)> {
    let probes = crate::reference_probes::reference_probes();
    let mut typed = std::collections::HashMap::new();
    probes
        .into_iter()
        .filter_map(|probe| {
            let call = probe["call"].as_str().unwrap();
            let operand = probe["construct"]
                .as_str()
                .is_some_and(|construct| construct.ends_with(OPERAND_FAMILY));
            for ty in named_types(call) {
                let outcome = *typed
                    .entry(ty.to_owned())
                    .or_insert_with(|| code(&format!("SELECT NULL::{ty}"), catalog));
                let known = match outcome {
                    Ok(()) => true,
                    Err(code) => operand && code != SqlCode::Namespace,
                };
                if !known {
                    return None;
                }
            }
            let sqlstate = probe["sqlstate"].as_str().map(str::to_owned);
            if let Some(construct) = probe["construct"].as_str() {
                let sql = format!("SELECT {call} FROM probes");
                let construct = Some(construct.to_owned());
                return Some((
                    Probe {
                        sql,
                        sqlstate,
                        construct,
                    },
                    false,
                ));
            }
            let (name, operator) = name(call);
            // The grammar reads `JSON(expr)` as the SQL/JSON constructor, not
            // a call to the function `json`, in the reference and here.
            if name == "json" {
                return None;
            }
            let admitted = catalog
                .symbols
                .iter()
                .any(|symbol| symbol.name == name && symbol.operator == operator);
            let sql = format!(
                "SELECT {} FROM probes",
                expression(call, probe["form"].as_str())
            );
            let probe = Probe {
                sql,
                sqlstate,
                construct: None,
            };
            Some((probe, admitted))
        })
        .collect()
}

/// The replays split the probes into this many partitions, each its own
/// test, so the test harness runs them in parallel.
const PARTITIONS: usize = 16;

/// The probes of partition `index` of `PARTITIONS`, by position in the
/// fixture.
fn partition(catalog: &SqlCatalog, index: usize) -> impl Iterator<Item = (Probe, bool)> {
    probes(catalog)
        .into_iter()
        .enumerate()
        .filter(move |(position, _)| position % PARTITIONS == index)
        .map(|(_, probe)| probe)
}

/// The refusal the frontend gives a probe of an unadmitted name the
/// reference answered with `sqlstate` (`None` when it resolved the call).
fn unadmitted_refusal(sql: &str, sqlstate: Option<&str>) -> SqlCode {
    match sqlstate {
        None => SqlCode::UnadmittedFunction,
        Some("42725") => SqlCode::AmbiguousFunction,
        Some("42883") => SqlCode::UndefinedFunction,
        Some("42809") => SqlCode::InvalidAggregate,
        Some("0A000") => SqlCode::Unsupported,
        Some("42703") => SqlCode::InvalidName,
        // The grammar reads the text as a special form (`EXTRACT`,
        // `POSITION`, a type constructor), not a function call, in the
        // reference and in the frontend's parser.
        Some("42601") => SqlCode::Syntax,
        // The reference resolves the call and then rejects its values: a
        // polymorphic result over only untyped NULLs (42804), an argument
        // that cannot be coerced to an internal type (42846).
        Some("42804" | "42846") => SqlCode::UnadmittedFunction,
        Some(other) => panic!("{sql}: unexpected reference SQLSTATE {other}"),
    }
}

/// Every probe of a name the catalog does not admit, in every call form, in
/// partition `index`, refuses or fails as the reference resolves it.
fn replay_unadmitted(index: usize) {
    let catalog = catalog();
    let mut differ = Vec::new();
    for (probe, admitted) in partition(&catalog, index) {
        if admitted || probe.construct.is_some() {
            continue;
        }
        let sql = &probe.sql;
        let expected = unadmitted_refusal(sql, probe.sqlstate.as_deref());
        let actual = code(sql, &catalog);
        if actual != Err(expected) {
            differ.push(format!("{sql}: reference {expected:?}, here {actual:?}"));
        }
    }
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
}

fn binder_missing_capability(code: DiagnosticCode) -> bool {
    let table = include_str!("../../../execution/contracts/refusal-classes.toml");
    let section = format!("[common_code.binder.{code:?}]");
    let mut lines = table.lines().skip_while(|line| line.trim() != section);
    assert!(lines.next().is_some(), "unclassified binder code {code:?}");
    lines
        .take_while(|line| !line.starts_with('['))
        .any(|line| line == "refusal = \"missing_capability\"")
}

/// Every admitted name keeps the reference's resolution and call-form errors,
/// including calls the frontend compiles. Valid calls may refuse only as a
/// capability or meaning gap.
fn replay_admitted(index: usize) {
    let catalog = catalog();
    let mut differ = Vec::new();
    let mut compared = 0;
    for (probe, admitted) in partition(&catalog, index) {
        if !admitted {
            continue;
        }
        let sql = &probe.sql;
        let (actual, binder) = match compile(sql, &catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(_) => (Ok(()), None),
            CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => {
                (Err(d.code), d.binder)
            }
        };
        let operator = sql.starts_with("SELECT (");
        compared += 1;
        if text_conversion_defect(&probe, actual) {
            continue;
        }
        let capability = matches!(
            actual,
            Err(SqlCode::UnadmittedFunction
                | SqlCode::UnadmittedType
                | SqlCode::UnadmittedForm
                | SqlCode::Unsupported)
        ) || actual == Err(SqlCode::Binder)
            && binder
                .as_ref()
                .is_some_and(|d| binder_missing_capability(d.code));
        let agrees = match probe.sqlstate.as_deref() {
            None if operator => {
                actual.is_ok()
                    || match binder.as_ref() {
                        Some(d) => binder_missing_capability(d.code),
                        None => matches!(
                            actual,
                            Err(SqlCode::UnadmittedFunction
                                | SqlCode::UnadmittedType
                                | SqlCode::UnadmittedForm)
                        ),
                    }
            }
            None => actual.is_ok() || capability,
            Some("42725") => actual == Err(SqlCode::AmbiguousFunction),
            Some("42883") => {
                actual == Err(SqlCode::UndefinedFunction)
                    || operator && actual == Err(SqlCode::TypeMismatch)
            }
            Some("42809") => actual == Err(SqlCode::InvalidAggregate),
            Some("0A000") => actual == Err(SqlCode::Unsupported),
            Some("42601") => actual == Err(SqlCode::Syntax),
            Some("42703") => actual == Err(SqlCode::InvalidName),
            Some(state) => {
                capability || actual.is_err_and(|code| reference_codes(state).contains(&code))
            }
        };
        if !agrees {
            differ.push(format!(
                "{sql}: reference {:?}, here {actual:?}",
                probe.sqlstate
            ));
        }
    }
    assert_ne!(compared, 0, "empty admitted partition");
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
}

#[test]
fn relocated_function_contracts_use_the_reference_resolver() {
    let mut catalog = catalog();
    for symbol in &mut catalog.symbols {
        if symbol.meaning == SqlMeaning::Floor {
            symbol.schema = "analytics".into();
        }
    }
    let probes = crate::reference_probes::reference_probes();
    for (call, expected) in [
        ("floor(NULL::boolean)", Err(SqlCode::UndefinedFunction)),
        ("floor(NULL::integer)", Ok(())),
        ("floor(NULL::numeric)", Err(SqlCode::Unsupported)),
    ] {
        let oracle = probes
            .iter()
            .find(|probe| probe["call"] == call && probe.get("form").is_none())
            .expect(call);
        assert_eq!(
            oracle["sqlstate"].as_str(),
            expected.err().and_then(SqlCode::sqlstate),
            "{call}: {oracle}"
        );
        let sql = format!("SELECT analytics.{call} FROM probes");
        assert_eq!(code(&sql, &catalog), expected, "{sql}");
    }
}

#[test]
fn bytea_coalesce_resolves_before_conditional_admission() {
    let catalog = catalog();
    let probes = crate::reference_probes::reference_probes();
    for (call, conditional) in [
        ("COALESCE(b, b)", true),
        ("COALESCE(b, NULL)", false),
        ("COALESCE(NULL, b)", false),
    ] {
        let oracle = probes
            .iter()
            .find(|probe| probe["call"] == call)
            .expect(call);
        assert!(oracle.get("sqlstate").is_none(), "{call}: {oracle}");
        let sql = format!("SELECT {call} FROM probes");
        if conditional {
            assert_eq!(code(&sql, &catalog), Err(SqlCode::UnadmittedType), "{sql}");
        } else {
            let CompileOutcome::Compiled(compiled) = compile(&sql, &catalog, &SqlLimits::default())
            else {
                panic!("{sql} did not compile");
            };
            assert_eq!(
                compiled.plan.graph().result.fields[0].value_type.data,
                DataType::Binary,
                "{sql}"
            );
        }
    }
}

/// Error expectations are captured PostgreSQL 18.6 / SQL spatial extension 3.6.4 answers.
#[test]
fn the_reference_error_of_an_expression_precedes_a_missing_capability_in_it() {
    let catalog = catalog();
    for (expression, expected) in [
        // 42883: floor(bytea), bool_and(bytea), sum(bytea).
        ("floor(COALESCE(b, b))", SqlCode::UndefinedFunction),
        ("bool_and(COALESCE(b, b))", SqlCode::UndefinedFunction),
        ("sum(CASE WHEN true THEN b END)", SqlCode::UndefinedFunction),
        // 42883: text = integer, double precision + text, text >= integer,
        // text ~~ integer.
        ("(id || 'x') = 1", SqlCode::UndefinedFunction),
        ("ST_X((id || 'x') = 1)", SqlCode::UndefinedFunction),
        ("ST_X(g) + (id || 'x')", SqlCode::UndefinedFunction),
        ("NULLIF(id || 'x', 1)", SqlCode::UndefinedFunction),
        ("(id || 'x') IN (1, 2)", SqlCode::UndefinedFunction),
        ("(id || 'x') BETWEEN 1 AND 2", SqlCode::UndefinedFunction),
        ("(id || 'x') BETWEEN 'a' AND 1", SqlCode::UndefinedFunction),
        ("(id || 'x') LIKE 1", SqlCode::UndefinedFunction),
        // 42883: an untyped simple-CASE subject is text, and text = integer
        // does not exist.
        (
            "CASE '99999999999' WHEN id::integer THEN b || b END",
            SqlCode::UndefinedFunction,
        ),
        // 42804: COALESCE types text and integer; argument of CASE/WHEN and
        // of NOT must be boolean.
        ("COALESCE(id || 'x', 1)", SqlCode::TypeMismatch),
        ("CASE WHEN id || 'x' THEN 1 END", SqlCode::TypeMismatch),
        ("NOT (id || 'x')", SqlCode::TypeMismatch),
        // 42846: cannot cast type bytea to boolean; COALESCE could not
        // convert type uuid to bytea.
        ("CAST(b || b AS boolean)", SqlCode::TypeMismatch),
        ("COALESCE(b || b, NULL::uuid)", SqlCode::TypeMismatch),
        // 42809: OVER on the plain function st_x; 0A000: DISTINCT on sum
        // called as a window function.
        ("ST_X(b || b) OVER ()", SqlCode::InvalidAggregate),
        (
            "sum(DISTINCT (id || 'x')::integer) OVER ()",
            SqlCode::Unsupported,
        ),
        // 22P02: invalid input syntax for type integer and boolean; 22003:
        // value out of range for type integer.
        (
            "COALESCE(b || b, 'xyz'::integer)",
            SqlCode::InvalidTextRepresentation,
        ),
        (
            "(b || b) IS NULL AND 'maybe'",
            SqlCode::InvalidTextRepresentation,
        ),
        (
            "CASE WHEN 'maybe' THEN b || b END",
            SqlCode::InvalidTextRepresentation,
        ),
        (
            "CASE WHEN 'abc' IN (id::integer, 2) THEN b || b END",
            SqlCode::InvalidTextRepresentation,
        ),
        // 22P02 against the result type of a call the catalog does not
        // admit: length(bytea) returns integer.
        (
            "'abc' IN (length(b || b), 2)",
            SqlCode::InvalidTextRepresentation,
        ),
        ("length(b || b) = 'abc'", SqlCode::InvalidTextRepresentation),
        (
            "CASE WHEN '99999999999' = id::integer THEN b || b END",
            SqlCode::NumericValueOutOfRange,
        ),
        // 42804: argument of FILTER must be boolean, before sum(json)
        // resolves.
        ("sum(NULL::json) FILTER (WHERE 1)", SqlCode::TypeMismatch),
        // 22023: NUMERIC precision 0, before date + unknown (42725) and
        // bytea = geometry (42725).
        (
            "CAST(NULL::date + '1' AS numeric(0))",
            SqlCode::TypeMismatch,
        ),
        (
            "CAST(b = NULL::geometry AS numeric(0))",
            SqlCode::TypeMismatch,
        ),
    ] {
        let sql = format!("SELECT {expression} FROM probes");
        assert_eq!(code(&sql, &catalog), Err(expected), "{sql}");
    }
    // 42704: type nosuchtype does not exist, in a join condition.
    for condition in ["lower(NULL::nosuchtype)", "(l.b || r.b) = NULL::nosuchtype"] {
        let sql = format!("SELECT 1 FROM probes AS l JOIN probes AS r ON {condition}");
        assert_eq!(code(&sql, &catalog), Err(SqlCode::Namespace), "{sql}");
    }
}

/// A simple CASE compares each WHEN value with its subject by the `=` the
/// reference resolves over their types, an untyped subject being text
/// (`transformCaseExpr`). Each SQLSTATE is the reference's for the query
/// (PostgreSQL 18.6, PostGIS 3.6.4): 42883 for text = integer and text =
/// bigint, 42725 for text = geometry, and `text = bytea` resolves to
/// `geometry = geometry` through PostGIS's implicit casts, a missing
/// capability here.
#[test]
fn an_untyped_simple_case_subject_is_text() {
    let catalog = catalog();
    for (expression, expected) in [
        ("CASE NULL WHEN 1 THEN true END", Err(SqlCode::TypeMismatch)),
        ("CASE '1' WHEN id THEN true END", Err(SqlCode::TypeMismatch)),
        (
            "CASE 't' WHEN g THEN true END",
            Err(SqlCode::AmbiguousFunction),
        ),
        (
            "CASE 't' WHEN b THEN true END",
            Err(SqlCode::UnadmittedFunction),
        ),
        ("CASE 'x' WHEN 'y' THEN true END", Ok(())),
        ("CASE NULL WHEN NULL THEN true END", Ok(())),
    ] {
        let sql = format!("SELECT {expression} FROM probes");
        assert_eq!(code(&sql, &catalog), expected, "{sql}");
    }
}

/// PostgreSQL resolves a column reference where its analysis meets it, so
/// an unknown (42703) or ambiguous (42702) column precedes a later operand's
/// undeclared type (42704) or missing capability, and an undeclared type
/// before the column precedes it. Each SQLSTATE is the reference's for the
/// query (PostgreSQL 18.6, PostGIS 3.6.4).
#[test]
fn column_errors_precede_the_operands_after_them() {
    let catalog = catalog();
    for (expression, expected) in [
        (
            "COALESCE(nosuchcol, NULL::nosuchtype)",
            SqlCode::InvalidName,
        ),
        ("nosuchcol = NULL::nosuchtype", SqlCode::InvalidName),
        ("NULL::nosuchtype = nosuchcol", SqlCode::Namespace),
    ] {
        let sql = format!("SELECT {expression} FROM probes");
        assert_eq!(code(&sql, &catalog), Err(expected), "{sql}");
    }
    for condition in ["(b || b) = NULL::nosuchtype", "(b || b) IS NULL"] {
        let sql = format!("SELECT 1 FROM probes AS l JOIN probes AS r ON {condition}");
        assert_eq!(code(&sql, &catalog), Err(SqlCode::AmbiguousName), "{sql}");
    }
}

/// A missing capability inside an expression the reference accepts stays a
/// missing capability (the reference analyzes each query without error):
/// - An operator over an operand the frontend cannot type (the result of
///   `ascii`, which it does not admit) has no type when its overloads
///   return different types: `#` returns bigint, integer and others, and
///   the reference has `chr(integer)` but no `chr(bigint)`.
/// - An untyped NULL is a boolean operand of AND.
/// - IN compares more than one constant as one array of their common type:
///   `bytea IN (geometry, geometry)` compares bytea with bytea, though
///   `bytea = geometry` alone is ambiguous (42725).
/// - IS [NOT] DISTINCT FROM an untyped NULL is a null test of the other
///   operand; it looks up no `=`, which json does not have.
/// - WITHIN GROUP's ordering expressions are arguments of the aggregate:
///   `percentile_cont(double precision, double precision)`,
///   `mode(bytea)`.
#[test]
fn expressions_the_reference_accepts_keep_their_missing_capability() {
    let catalog = catalog();
    for (expression, expected) in [
        ("chr(ascii(id::text) # 1)", SqlCode::UnadmittedFunction),
        ("NULL AND (b || b) IS NULL", SqlCode::UnadmittedFunction),
        (
            "(b || b) IN (NULL::geometry, NULL::geometry)",
            SqlCode::UnadmittedFunction,
        ),
        (
            "(b || b) IS DISTINCT FROM NULL",
            SqlCode::UnadmittedFunction,
        ),
        (
            "NULL IS NOT DISTINCT FROM (b || b)",
            SqlCode::UnadmittedFunction,
        ),
        ("NULL IS DISTINCT FROM NULL::json", SqlCode::UnadmittedType),
        (
            "CASE WHEN (NULL) IS NOT DISTINCT FROM NULL::json THEN b || b END",
            SqlCode::UnadmittedType,
        ),
        (
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY id)",
            SqlCode::Unsupported,
        ),
        (
            "mode() WITHIN GROUP (ORDER BY b || b)",
            SqlCode::Unsupported,
        ),
    ] {
        let sql = format!("SELECT {expression} FROM probes");
        assert_eq!(code(&sql, &catalog), Err(expected), "{sql}");
    }
}

/// The codes the frontend refuses a construct with when the reference
/// rejects it with `sqlstate`: an operator's 42883 is `UndefinedFunction`,
/// or `TypeMismatch` where the frontend types the operands itself; a
/// condition that is not boolean or values without a common type (42804,
/// 42846) are `TypeMismatch`.
fn construct_refusals(sql: &str, sqlstate: &str) -> &'static [SqlCode] {
    match reference_codes(sqlstate) {
        [] => panic!("{sql}: unexpected reference SQLSTATE {sqlstate}"),
        codes => codes,
    }
}

/// The codes the frontend gives an error the reference raises with
/// `sqlstate`; none for one it has no code for.
fn reference_codes(sqlstate: &str) -> &'static [SqlCode] {
    match sqlstate {
        "42883" => &[SqlCode::UndefinedFunction, SqlCode::TypeMismatch],
        "42725" => &[SqlCode::AmbiguousFunction],
        "42804" | "42846" => &[SqlCode::TypeMismatch],
        "22P02" => &[SqlCode::InvalidTextRepresentation],
        "22003" => &[SqlCode::NumericValueOutOfRange],
        "22008" => &[SqlCode::DatetimeValueOutOfRange],
        "42704" => &[SqlCode::Namespace],
        "42809" => &[SqlCode::InvalidAggregate],
        _ => &[],
    }
}

/// A frontend typing defect the text concatenation probes expose:
/// `(NULL || NULL::text)` and `(NULL::text || NULL::text)`, the corpus's
/// text-valued operator expressions, are refused as `TypeMismatch` where
/// the reference converts the text value to geometry through PostGIS's
/// implicit `geometry(text)` cast (against the geometry column `g` or the
/// bytea column `b`, which it also casts to geometry) or explicitly to
/// double precision, and where it finds `text = geometry` ambiguous
/// (42725). A text column takes the same refusals.
fn text_conversion_defect(probe: &Probe, actual: Result<(), SqlCode>) -> bool {
    matches!(probe.sqlstate.as_deref(), None | Some("42725"))
        && actual == Err(SqlCode::TypeMismatch)
        && probe.sql.contains(" || NULL::text)")
}

/// The construct label suffix of the operand family.
const OPERAND_FAMILY: &str = " (operand)";

/// Every construct and call form of the operand family, over a NULL
/// constant, a type without equality and untyped string literals, is
/// refused as invalid SQL only where the reference rejects it, and then
/// with the reference's code: one the reference analyzes binds or refuses
/// as a missing capability or an unsupported meaning, and one it rejects
/// may keep such a refusal where the frontend does not model the step
/// that raises the error (a literal's input other than integer and
/// boolean, a VARIADIC or WITHIN GROUP call, an aggregate's checks).
/// The frontend's typing differs from the reference's only in
/// [`text_conversion_defect`], which must still occur.
#[test]
fn operand_constructs_are_refused_as_invalid_only_where_the_reference_rejects_them() {
    let catalog = catalog();
    let (mut differ, mut compared) = (Vec::new(), std::collections::BTreeSet::new());
    let mut known = 0;
    for (probe, _) in probes(&catalog) {
        if !probe
            .construct
            .as_deref()
            .is_some_and(|construct| construct.ends_with(OPERAND_FAMILY))
        {
            continue;
        }
        let sql = &probe.sql;
        let actual = code(sql, &catalog);
        if text_conversion_defect(&probe, actual) {
            known += 1;
            continue;
        }
        let capability = matches!(
            actual,
            Err(SqlCode::UnadmittedFunction | SqlCode::UnadmittedType | SqlCode::Unsupported)
        );
        let agrees = match probe.sqlstate.as_deref() {
            None => actual.is_ok() || capability,
            Some(sqlstate) => {
                capability || actual.is_err_and(|code| reference_codes(sqlstate).contains(&code))
            }
        };
        if !agrees {
            differ.push(format!(
                "{sql}: reference {:?}, here {actual:?}",
                probe.sqlstate
            ));
        }
        compared.insert((probe.sqlstate, actual.is_ok() || capability));
    }
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
    assert_ne!(
        known, 0,
        "a text value the reference converts no longer occurs; remove it"
    );
    for outcome in [(None, true), (Some("22P02".to_owned()), false)] {
        assert!(compared.contains(&outcome), "{outcome:?} never compared");
    }
}

/// Every construct over an operator expression refuses as the reference
/// analyzes it: a construct the reference rejects with the code of its
/// SQLSTATE, before any missing capability inside it, and one the reference
/// analyzes binds or refuses as a missing capability or an unsupported
/// meaning, never as invalid SQL.
#[test]
fn constructs_refuse_as_the_reference_analyzes_them() {
    let catalog = catalog();
    let (mut differ, mut compared) = (Vec::new(), std::collections::BTreeSet::new());
    let mut known = 0;
    for (probe, _) in probes(&catalog) {
        if probe
            .construct
            .as_deref()
            .is_none_or(|construct| construct.ends_with(OPERAND_FAMILY))
        {
            continue;
        }
        let sql = &probe.sql;
        let actual = code(sql, &catalog);
        if text_conversion_defect(&probe, actual) {
            known += 1;
            continue;
        }
        let agrees = match probe.sqlstate.as_deref() {
            None => matches!(
                actual,
                Ok(())
                    | Err(SqlCode::UnadmittedFunction
                        | SqlCode::UnadmittedType
                        | SqlCode::Unsupported)
            ),
            Some(sqlstate) => {
                actual.is_err_and(|code| construct_refusals(sql, sqlstate).contains(&code))
            }
        };
        if !agrees {
            differ.push(format!(
                "{sql}: reference {:?}, here {actual:?}",
                probe.sqlstate
            ));
        }
        compared.insert(probe.sqlstate);
    }
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
    assert_ne!(
        known, 0,
        "a text value the reference converts no longer occurs; remove it"
    );
    for sqlstate in [None, Some("42883"), Some("42804")] {
        assert!(
            compared.contains(&sqlstate.map(str::to_owned)),
            "{sqlstate:?} never compared"
        );
    }
}

macro_rules! partitions {
    ($replay:ident: $($test:ident = $index:literal),* $(,)?) => {
        $(
            #[test]
            fn $test() {
                $replay($index);
            }
        )*
    };
}

/// The unadmitted replay, one test per partition.
mod unadmitted_reference_calls_refuse_as_the_reference_resolves_them {
    use super::*;
    partitions!(replay_unadmitted:
        partition_00 = 0, partition_01 = 1, partition_02 = 2, partition_03 = 3,
        partition_04 = 4, partition_05 = 5, partition_06 = 6, partition_07 = 7,
        partition_08 = 8, partition_09 = 9, partition_10 = 10, partition_11 = 11,
        partition_12 = 12, partition_13 = 13, partition_14 = 14, partition_15 = 15,
    );
}

/// The admitted replay, one test per partition.
mod admitted_reference_calls_keep_the_reference_resolution {
    use super::*;
    partitions!(replay_admitted:
        partition_00 = 0, partition_01 = 1, partition_02 = 2, partition_03 = 3,
        partition_04 = 4, partition_05 = 5, partition_06 = 6, partition_07 = 7,
        partition_08 = 8, partition_09 = 9, partition_10 = 10, partition_11 = 11,
        partition_12 = 12, partition_13 = 13, partition_14 = 14, partition_15 = 15,
    );
}

/// The replays compare every outcome they classify: the unadmitted probes
/// expect each refusal, and among the admitted names the frontend refuses
/// at overload resolution are calls the reference rejects and calls it
/// resolves.
#[test]
fn the_replays_compare_every_outcome_class() {
    let catalog = catalog();
    let probes = probes(&catalog);
    let expected: Vec<_> = probes
        .iter()
        .filter(|(probe, admitted)| !admitted && probe.construct.is_none())
        .map(|(probe, _)| unadmitted_refusal(&probe.sql, probe.sqlstate.as_deref()))
        .collect();
    for code in [
        SqlCode::UnadmittedFunction,
        SqlCode::AmbiguousFunction,
        SqlCode::UndefinedFunction,
        SqlCode::InvalidAggregate,
        SqlCode::Unsupported,
    ] {
        assert!(expected.contains(&code), "{code:?} never compared");
    }
    let refused = |sqlstate: Option<&str>| {
        probes.iter().any(|(probe, admitted)| {
            *admitted
                && probe.sqlstate.as_deref() == sqlstate
                && matches!(
                    code(&probe.sql, &catalog),
                    Err(SqlCode::TypeMismatch
                        | SqlCode::UndefinedFunction
                        | SqlCode::AmbiguousFunction
                        | SqlCode::UnadmittedFunction)
                )
        })
    };
    assert!(refused(Some("42883")) && refused(None));
}

/// The three kinds of call the classification separates: an aggregate and a
/// scalar function the reference defines for the argument types are missing
/// capabilities; a name it does not define, and a defined name no overload
/// of which accepts the arguments, are PostgreSQL's 42883.
#[test]
fn reference_definitions_decide_the_refusal_class() {
    let catalog = catalog();
    for (sql, expected) in [
        (
            "SELECT ST_MemUnion(g) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_UnaryUnion(g, 0.01) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_NoSuchFunction(g) FROM probes",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_CollectionExtract(id) FROM probes",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_Union(id) FROM probes",
            SqlCode::UndefinedFunction,
        ),
    ] {
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("{sql}: expected a refusal");
        };
        assert_eq!(diagnostic.code, expected, "{sql}");
        assert_eq!(diagnostic.offset, sql.find("ST_"), "{sql}");
    }
    assert_eq!(SqlCode::UndefinedFunction.sqlstate(), Some("42883"));
}
