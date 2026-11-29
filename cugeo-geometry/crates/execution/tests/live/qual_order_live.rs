// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Qual order, millisecond against microsecond timestamps and non-constant
//! IN lists, run through the public local-file path on the GPU against
//! PostgreSQL's rows and errors.
//!
//! Each case compares its rows in declared order or as a bag. The query
//! profile must show multiple input chunks at its declared forced sizes.
//! A case declaring no split sizes must show one chunk even at forced sizes,
//! except a prefix LIMIT, which can finish after any sufficient prefix.

use crate::postgres_errors;

use postgres_errors::{ErrorCase, VALUE_ERRORS_MARK};
use sha2::{Digest, Sha256};

use cugeo_geometry_execution::{
    data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_configured, execute_local_file_query_with_options,
        native_build_identity, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const CHILD: &str = "SPATIAL_EXECUTION_QUAL_ORDER_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "qual-order-run ";
const EVIDENCE_MARK: &str = "qual-order-evidence ";
const ERROR_MARK: &str = "qual-order-error";
const RUN_CHUNKS: [Option<u64>; 3] = [None, Some(1), Some(7)];
const TEST: &str = "qual_order_live::qual_order_matches_postgresql";
const PARAMETER_TEST: &str = "qual_order_live::parameter_qual_cost_matches_postgresql";
const PARAMETER_CHILD: &str = "SPATIAL_EXECUTION_QUAL_PARAMETER_CHILD";
const PARAMETER_RUN: &str = "qual-parameter-run ";
/// The outer input's name in the manifest's `input_sha256`, relative to cugeo-geometry/.
const OUTER_INPUT: &str = "crates/execution/tests/fixtures/lateral-knn/outer_rows.parquet";
fn input_tables(directory: &Path) -> Vec<String> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("manifest.json")).unwrap()).unwrap();
    let tables: Vec<_> = manifest["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect();
    assert!(!tables.is_empty());
    assert_eq!(tables.iter().collect::<BTreeSet<_>>().len(), tables.len());
    tables
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qual-order")
}

fn digest(path: &std::path::Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}

fn outer_file() -> PathBuf {
    root()
        .parent()
        .unwrap()
        .join("lateral-knn/outer_rows.parquet")
}

struct Case {
    name: String,
    chunks: Vec<u64>,
    prefix_limit: bool,
    ordered: bool,
    columns: Option<serde_json::Value>,
    /// The error of a case PostgreSQL rejects.
    error: Option<ErrorCase>,
    delivery_error: Option<ErrorCase>,
}

fn cases() -> Vec<Case> {
    cases_in(&root(), &outer_file())
}

fn cases_in(directory: &Path, outer: &Path) -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(directory.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        Some(digest(outer).as_str()),
        manifest["input_sha256"][OUTER_INPUT].as_str(),
        "retained outer input drift"
    );
    assert!(manifest["reference"]["build"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let mut cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let chunks: Vec<u64> = case["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|size| size.as_u64().unwrap())
                .collect();
            assert!(
                chunks.iter().all(|size| RUN_CHUNKS.contains(&Some(*size))),
                "{} declares an unexecuted chunk size: {chunks:?}",
                case["name"]
            );
            Case {
                name: case["name"].as_str().unwrap().to_owned(),
                chunks,
                prefix_limit: case
                    .get("prefix_limit")
                    .map(|v| v.as_bool().unwrap())
                    .unwrap_or(false),
                ordered: case["ordered"].as_bool().unwrap(),
                columns: Some(case["columns"].clone()),
                error: None,
                delivery_error: case.get("delivery_error").map(|error| {
                    assert!(!error["model"].as_str().unwrap().is_empty());
                    assert!(CUGEO_GEOMETRY_CUDF_STATUSES
                        .iter()
                        .any(|(name, _)| Some(*name) == error["code"].as_str()));
                    ErrorCase::parse(error)
                }),
            }
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no error cases");
    cases.extend(errors.iter().map(|case| {
        let code = case["code"].as_str().unwrap();
        assert!(
            CUGEO_GEOMETRY_CUDF_STATUSES
                .iter()
                .any(|(name, _)| *name == code),
            "unknown native error code for {}",
            case["name"]
        );
        Case {
            name: case["name"].as_str().unwrap().to_owned(),
            chunks: Vec::new(),
            prefix_limit: false,
            ordered: false,
            columns: None,
            error: Some(ErrorCase::parse(case)),
            delivery_error: None,
        }
    }));
    let names: BTreeSet<_> = cases.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(names.len(), cases.len(), "duplicate fixture case");
    let expected_files: BTreeSet<_> = cases
        .iter()
        .flat_map(|case| {
            let sql = format!("{}.sql", case.name);
            let rows = (case.error.is_none()).then(|| format!("{}.tsv", case.name));
            std::iter::once(sql).chain(rows)
        })
        .collect();
    let hashes = manifest["sha256"].as_object().unwrap();
    let recorded: BTreeSet<_> = expected_files
        .iter()
        .cloned()
        .chain(
            input_tables(directory)
                .iter()
                .map(|table| format!("{table}.parquet")),
        )
        .collect();
    assert_eq!(
        hashes.keys().cloned().collect::<BTreeSet<_>>(),
        recorded,
        "fixture hash inventory"
    );
    for (name, hash) in hashes {
        let data = fs::read(directory.join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(data)),
            hash.as_str().unwrap(),
            "{name}"
        );
    }
    let present: BTreeSet<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".sql") || name.ends_with(".tsv"))
        .collect();
    assert_eq!(present, expected_files, "fixture file inventory");
    cases
}

fn rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

fn same_rows(actual: &str, expected: &str, ordered: bool) -> bool {
    if ordered {
        actual == expected
    } else {
        rows(actual) == rows(expected)
    }
}

fn checked_evidence(stderr: &str) -> &str {
    let mut lines = stderr
        .lines()
        .filter(|line| line.starts_with(EVIDENCE_MARK));
    let line = lines.next().expect("missing qual-order identity evidence");
    assert!(
        lines.next().is_none(),
        "duplicate qual-order identity evidence"
    );
    let evidence: serde_json::Value =
        serde_json::from_str(line.strip_prefix(EVIDENCE_MARK).unwrap()).unwrap();
    let digest = |field: &serde_json::Value| {
        field.as_str().is_some_and(|value| {
            value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
    };
    for name in ["manifest_sha256", "qa_sha256", "qb_sha256", "outer_sha256"] {
        assert!(
            digest(&evidence[name]),
            "missing or malformed {name} evidence"
        );
    }
    let named = |field: &serde_json::Value| field.as_str().is_some_and(|value| !value.is_empty());
    assert!(
        named(&evidence["reference"]["build"]),
        "missing or malformed reference evidence"
    );
    assert!(
        named(&evidence["library"]),
        "missing or malformed library evidence"
    );
    let native = &evidence["native_build_identity"];
    assert!(
        digest(&native["contract_digest"]),
        "missing native public contract identity"
    );
    assert!(
        digest(&native["complete_backend_digest"]),
        "missing native backend digest"
    );
    assert!(
        native["components"]
            .as_array()
            .is_some_and(|parts| !parts.is_empty()
                && parts.iter().all(|part| {
                    part["kind"].as_u64().is_some()
                        && part["name"].as_str().is_some()
                        && part["version"].as_str().is_some()
                        && digest(&part["identity"])
                })),
        "missing native component identities"
    );
    line
}

#[test]
fn qual_order_fixture_and_rows_fail_closed_on_host() {
    let hash = "0".repeat(64);
    let good = serde_json::json!({
        "manifest_sha256": hash,
        "qa_sha256": hash,
        "qb_sha256": hash,
        "outer_sha256": hash,
        "reference": {"build": "pinned host parser control"},
        "library": "/host-parser-control",
        "native_build_identity": {
            "contract_digest": "5c".repeat(32),
            "complete_backend_digest": hash,
            "components": [{"kind": 1, "name": "host", "version": "test", "identity": hash}],
        },
    });
    let line = format!("{EVIDENCE_MARK}{good}");
    assert_eq!(checked_evidence(&line), line);
    let mut bare_reference = good.clone();
    bare_reference["reference"] = serde_json::json!("pinned host parser control");
    let mut missing_component = good.clone();
    missing_component["native_build_identity"]["components"][0]["identity"] =
        serde_json::Value::Null;
    for bad in [
        "".to_owned(),
        format!("{EVIDENCE_MARK}{{"),
        format!("{line}\n{line}"),
        format!("{EVIDENCE_MARK}{{}}"),
        format!(
            "{EVIDENCE_MARK}{}",
            serde_json::json!({"native_build_identity": {}})
        ),
        format!("{EVIDENCE_MARK}{bare_reference}"),
        format!("{EVIDENCE_MARK}{missing_component}"),
    ] {
        assert!(std::panic::catch_unwind(|| checked_evidence(&bad)).is_err());
    }

    let expected = fs::read_to_string(root().join("direct-null-duplicate-payload.tsv")).unwrap();
    let lines: Vec<_> = expected.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[1], lines[3]);
    let wrong = format!("{}\n{}\n{}\n{}\n", lines[1], lines[1], lines[2], lines[3]);
    assert!(!same_rows(&expected, &wrong, true));
    assert!(!same_rows(&expected, &wrong, false));
    assert!(same_rows("", "", true));
    assert!(!same_rows("", &expected, true));
    let reordered = format!("{}\n{}\n{}\n{}\n", lines[1], lines[0], lines[2], lines[3]);
    assert!(!same_rows(&expected, &reordered, true));
    assert!(same_rows(&expected, &reordered, false));

    let scratch = std::env::temp_dir().join(format!(
        "qual-order-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&scratch).unwrap();
    for entry in fs::read_dir(root()).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), scratch.join(entry.file_name())).unwrap();
    }
    let rejects = |outer: &Path| std::panic::catch_unwind(|| cases_in(&scratch, outer)).is_err();
    assert!(!rejects(&outer_file()));
    let tsv = scratch.join("direct-null-duplicate-payload.tsv");
    fs::write(&tsv, &wrong).unwrap();
    assert!(
        rejects(&outer_file()),
        "wrong valid row must violate its hash"
    );
    fs::write(&tsv, &expected).unwrap();
    fs::remove_file(&tsv).unwrap();
    assert!(rejects(&outer_file()), "missing expected rows must fail");
    fs::write(&tsv, &expected).unwrap();

    let manifest_file = scratch.join("manifest.json");
    let original = fs::read(&manifest_file).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(&original).unwrap();
    let mut missing = manifest.clone();
    missing["cases"].as_array_mut().unwrap().remove(0);
    let mut duplicate = manifest.clone();
    duplicate["cases"]
        .as_array_mut()
        .unwrap()
        .push(manifest["cases"][0].clone());
    let mut empty = manifest.clone();
    empty["cases"] = serde_json::json!([]);
    let mut unknown_error = manifest.clone();
    unknown_error["errors"][0]["code"] = serde_json::json!("CUGEO_GEOMETRY_CUDF_UNKNOWN_STATUS");
    let mut malformed_error = manifest;
    malformed_error["errors"][0]["postgresql"]["message"] = serde_json::Value::Null;
    for changed in [missing, duplicate, empty, unknown_error, malformed_error] {
        fs::write(&manifest_file, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(
            rejects(&outer_file()),
            "malformed fixture inventory must fail"
        );
    }
    let mut unrun_chunk: serde_json::Value = serde_json::from_slice(&original).unwrap();
    unrun_chunk["cases"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|case| case["name"] == "outer-row-null-payload")
        .unwrap()["chunks"] = serde_json::json!([2]);
    fs::write(&manifest_file, serde_json::to_vec(&unrun_chunk).unwrap()).unwrap();
    let unrun_chunk_rejected = rejects(&outer_file());
    fs::write(&manifest_file, original).unwrap();
    let bad_outer = scratch.join("outer.parquet");
    fs::write(&bad_outer, b"wrong retained input").unwrap();
    assert!(rejects(&bad_outer), "retained input drift must fail");
    assert!(!rejects(&outer_file()));
    fs::remove_dir_all(scratch).unwrap();
    assert!(unrun_chunk_rejected, "declared chunks must be executed");
}

fn run(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for table in input_tables(&root()) {
        file_catalog
            .insert_file(&table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    file_catalog
        .insert_file("outer_rows", outer_file())
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

/// Every (case, chunk rows, fusion) run in order; `None` reads input whole.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Option<u64>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in RUN_CHUNKS {
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                runs.push((label, case, chunk_rows, fusion));
            }
        }
    }
    runs
}

fn child() {
    let cases = cases();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    eprintln!(
        "{EVIDENCE_MARK}{}",
        serde_json::json!({
            "manifest_sha256": digest(&root().join("manifest.json")),
            "reference": manifest["reference"],
            "qa_sha256": digest(&root().join("qa.parquet")),
            "qb_sha256": digest(&root().join("qb.parquet")),
            "outer_sha256": digest(&outer_file()),
            "library": &bootstrap.library,
            "native_build_identity": native_build_identity(&bootstrap).unwrap(),
        })
    );
    let mut native_value_errors = 0;
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let outcome = run(case, &bootstrap, fusion);
        match &case.error {
            Some(error) => {
                let failure = outcome.expect_err(&label);
                native_value_errors += usize::from(error.check(&label, &failure));
                eprintln!("{ERROR_MARK}");
            }
            None => {
                if let (Some(error), Err(failure)) = (&case.delivery_error, &outcome) {
                    native_value_errors += usize::from(error.check(&label, failure));
                    eprintln!("{ERROR_MARK}");
                    continue;
                }
                let tsv = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                let expected =
                    fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                let (_, body) = tsv.split_once('\n').expect("query result needs a header");
                assert!(same_rows(body, &expected, case.ordered), "{label}:\n{tsv}");
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    eprintln!("{VALUE_ERRORS_MARK}{native_value_errors}");
}

fn parameter_type(metadata: &serde_json::Value) -> cugeo_geometry_plan::ValueType {
    match metadata["oid"].as_u64().unwrap() {
        16 => cugeo_geometry_plan::ValueType::boolean(true),
        23 => cugeo_geometry_plan::ValueType::int32(true),
        oid => panic!("unhandled captured parameter OID {oid}"),
    }
}

fn parameter_bindings(
    bind: &serde_json::Value,
    types: &[serde_json::Value],
) -> Vec<cugeo_geometry_execution::file_query::ParameterBinding> {
    use cugeo_geometry_execution::file_query::{ParameterBinding, ParameterValue};
    let values = bind["values"].as_array().unwrap();
    assert_eq!(values.len(), types.len());
    values
        .iter()
        .zip(types)
        .enumerate()
        .map(|(index, (value, metadata))| {
            let payload = if value.is_null() {
                None
            } else {
                Some(match metadata["oid"].as_u64().unwrap() {
                    16 => ParameterValue::Boolean(value.as_bool().unwrap()),
                    23 => ParameterValue::Int32(i32::try_from(value.as_i64().unwrap()).unwrap()),
                    oid => panic!("unhandled captured parameter OID {oid}"),
                })
            };
            ParameterBinding {
                name: (index + 1).to_string(),
                value_type: parameter_type(metadata),
                value: payload,
            }
        })
        .collect()
}

fn parameter_catalog(
    config: &mut cugeo_geometry_execution::file_query::FileQueryConfig,
    types: &[serde_json::Value],
) {
    for (index, metadata) in types.iter().enumerate() {
        let index = u32::try_from(index + 1).unwrap();
        config
            .sql_catalog
            .parameters
            .insert(index, parameter_type(metadata));
        config.sql_catalog.parameter_types.insert(
            index,
            cugeo_geometry_sql::SqlTypeKey::new(
                metadata["schema"].as_str().unwrap(),
                metadata["name"].as_str().unwrap(),
            ),
        );
    }
}

fn reference_names(reference: &serde_json::Value) -> Vec<&str> {
    reference["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field["name"].as_str().unwrap())
        .collect()
}

fn reference_tsv(reference: &serde_json::Value) -> String {
    let escape = |value: &serde_json::Value| match value.as_str() {
        None => "\\N".to_owned(),
        Some(value) => value
            .replace('\\', "\\\\")
            .replace('\t', "\\t")
            .replace('\n', "\\n")
            .replace('\r', "\\r"),
    };
    let mut output = String::new();
    for row in reference["rows"].as_array().unwrap() {
        let cells: Vec<_> = row
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(index, value)| {
                if reference["columns"][index]["oid"] == 16 && !value.is_null() {
                    match value.as_str().unwrap() {
                        "t" => "true".to_owned(),
                        "f" => "false".to_owned(),
                        value => panic!("invalid reference Boolean {value:?}"),
                    }
                } else {
                    escape(value)
                }
            })
            .collect();
        output.push_str(&cells.join("\t"));
        output.push('\n');
    }
    output
}

fn check_parameter_result(
    label: &str,
    outcome: Result<
        cugeo_geometry_execution::grouped_request::GroupedHostResult,
        cugeo_geometry_execution::query_cli::LocalFileQueryError,
    >,
    description: &serde_json::Value,
    reference: &serde_json::Value,
    planning_error: bool,
    fields: Option<&[cugeo_geometry_plan::Field]>,
) {
    if reference["error"].is_null() {
        let result = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
        let actual_fields: Vec<_> = result
            .columns()
            .iter()
            .map(|column| column.field())
            .collect();
        if let Some(fields) = fields {
            assert_eq!(actual_fields, fields.iter().collect::<Vec<_>>());
        }
        let names: Vec<_> = actual_fields
            .iter()
            .map(|field| field.name.as_str())
            .collect();
        assert_eq!(names, reference_names(description), "{label}");
        assert_eq!(names, reference_names(reference), "{label}");
        assert_eq!(reference["columns"], description["columns"], "{label}");
        for (field, metadata) in actual_fields
            .iter()
            .zip(description["columns"].as_array().unwrap())
        {
            let expected = match metadata["oid"].as_u64().unwrap() {
                16 => cugeo_geometry_plan::ValueType::boolean(true),
                23 => cugeo_geometry_plan::ValueType::int32(true),
                20 => cugeo_geometry_plan::ValueType::int64(true),
                25 => cugeo_geometry_plan::ValueType::text(true),
                701 => cugeo_geometry_plan::ValueType::float64(true),
                oid => panic!("unhandled reference result OID {oid}"),
            };
            assert_eq!(field.value_type.data, expected.data, "{label}");
            assert_eq!(metadata["typmod"], -1, "primitive result typmod");
        }
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        assert_eq!(
            rows(tsv.split_once('\n').unwrap().1),
            rows(&reference_tsv(reference)),
            "{label}"
        );
    } else {
        let error = outcome.expect_err(label);
        let sqlstate = reference["error"]["sqlstate"].as_str().unwrap();
        let (frontend, native) = match sqlstate {
            "22012" => ("DivisionByZero", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO"),
            "22003" => (
                "NumericValueOutOfRange",
                "CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE",
            ),
            other => panic!("{label}: unhandled reference SQLSTATE {other}"),
        };
        ErrorCase::parse(&serde_json::json!({"postgresql": reference["error"],
            "code": if planning_error { frontend } else { native },
            "sqlstate": sqlstate}))
        .check(label, &error);
    }
}

fn parameter_reference<'a>(
    case: &'a serde_json::Value,
    inventory: &[&'a serde_json::Value],
    index: usize,
) -> std::borrow::Cow<'a, serde_json::Value> {
    let generic = &case["observations"]["force_generic_plan"];
    match case.get("policy_difference") {
        Some(policy) if policy.get("empty_input_model").is_some() => {
            std::borrow::Cow::Owned(serde_json::json!({"error": null,
                "columns": generic["description"]["columns"], "rows": []}))
        }
        Some(policy) => std::borrow::Cow::Borrowed(
            &inventory
                .iter()
                .find(|candidate| candidate["name"] == policy["demand_control"])
                .expect("input-derived demand control")["observations"]["force_generic_plan"]
                ["executions"][index],
        ),
        None => std::borrow::Cow::Borrowed(&generic["executions"][index]),
    }
}

fn qualify_parameters(bootstrap: &NativeQueryBootstrap) {
    use cugeo_geometry_execution::{
        file_query::{
            install_sql_sources, sql_source_assignments, BoundQuery, ResultGeometryEncoding,
        },
        query_cli::{QuerySession, SessionMemory},
    };
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let inventory: Vec<_> = ["parameters", "parameter_controls"]
        .into_iter()
        .flat_map(|key| manifest[key].as_array().expect("captured parameter corpus"))
        .collect();
    assert!(!inventory.is_empty());
    let mut checked = 0;
    let mut expected_count = 0;
    let mut checked_by_role = std::collections::BTreeMap::<String, usize>::new();
    for case in &inventory {
        let generic = &case["observations"]["force_generic_plan"];
        assert_eq!(generic["profile"], "force_generic_plan");
        let types = generic["parameter_types"].as_array().unwrap();
        let binds = case["values"].as_array().unwrap();
        let expected = generic["executions"].as_array().unwrap();
        assert_eq!(binds.len(), expected.len());
        let inferred_control = case["declared_oids"]
            .as_array()
            .unwrap()
            .iter()
            .all(|oid| oid == 0);
        expected_count += binds.len() * 6;
        for chunk in [None, Some("1"), Some("7")] {
            match chunk {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let mut files = LocalFileCatalog::new();
                for table in input_tables(&root()) {
                    files
                        .insert_file(&table, root().join(format!("{table}.parquet")))
                        .unwrap();
                }
                let request = LocalFileQueryRequest {
                    sql: case["sql"].as_str().unwrap().to_owned(),
                    sql_path: root().join("manifest.json"),
                    file_catalog: files.clone(),
                };
                let mut session = QuerySession::new(
                    bootstrap.clone(),
                    0,
                    SessionMemory {
                        device_memory_limit_bytes: 4 * 1024 * 1024 * 1024,
                        ..SessionMemory::default()
                    },
                )
                .unwrap()
                .with_select_options(SelectOptions {
                    fusion,
                    ..SelectOptions::default()
                });
                let mut compiled = None;
                for (index, (bind, reference)) in binds.iter().zip(expected).enumerate() {
                    assert_eq!(bind["name"], reference["name"]);
                    let label = format!("{} {} {fusion:?} {chunk:?}", case["name"], bind["name"]);
                    eprintln!("{PARAMETER_RUN}prepared {label}");
                    let parameters = parameter_bindings(bind, types);
                    let mut planning_error = false;
                    let outcome = session.execute_compiled(
                        sql_source_assignments(&files).unwrap(),
                        ResultGeometryEncoding::Ewkb,
                        |discovery, semantics, options| {
                                let (catalog, _) = install_sql_sources(discovery, cugeo_geometry_sql::SqlCatalog {
                                    semantics: semantics.clone(), ..cugeo_geometry_sql::SqlCatalog::default()
                                })?;
                                let mut config = cugeo_geometry_execution::file_query::FileQueryConfig::new(catalog);
                                parameter_catalog(&mut config, types);
                                if compiled.is_none() {
                                    match cugeo_geometry_sql::compile(&request.sql, &config.sql_catalog, &config.sql_limits) {
                                        cugeo_geometry_sql::CompileOutcome::Compiled(result) => compiled = Some(result),
                                        cugeo_geometry_sql::CompileOutcome::Invalid(failure) | cugeo_geometry_sql::CompileOutcome::NeedsBindings(failure) => {
                                            planning_error = true;
                                            return Err(cugeo_geometry_execution::file_query::FileQueryError::caused(
                                                cugeo_geometry_execution::file_query::FileQueryStage::SqlCompilation,
                                                failure.binder.as_deref().unwrap_or_else(|| panic!("{label}: unexpected SQL diagnostic {failure:?}")).clone().into(),
                                            ));
                                        }
                                    }
                                }
                                let compiled = compiled.as_ref().unwrap();
                                let columns = generic["description"]["columns"].as_array().unwrap();
                                assert_eq!(compiled.result_columns().len(), columns.len(), "{label}");
                                for (actual, expected) in compiled.result_columns().iter().zip(columns) {
                                    let name = match expected["oid"].as_u64().unwrap() {
                                        16 => "bool", 23 => "int4", 20 => "int8", 25 => "text", 701 => "float8",
                                        oid => panic!("unhandled reference result OID {oid}"),
                                    };
                                    assert_eq!(actual.sql_type.as_ref(), Some(&cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name)), "{label}");
                                    assert_eq!(i64::from(actual.typmod), expected["typmod"].as_i64().unwrap(), "{label}");
                                }
                                Ok(BoundQuery {
                                    plan: compiled.plan.clone(),
                                    declarations: compiled.declarations.clone(),
                                    semantics: semantics.clone(),
                                    options: options.clone(),
                                    parameters: parameters.clone(),
                                })
                        },
                    ).map(|mut result| {
                                let compiled = compiled.as_ref().unwrap();
                                assert_eq!(result.fields(), &compiled.plan.graph().result.fields);
                                result.export_host().unwrap()
                            });
                    let outcome = if planning_error {
                        execute_local_file_query_configured(&request, bootstrap, &[], |config| {
                            config.select.fusion = fusion;
                            parameter_catalog(config, types);
                            config.parameters = parameters.clone();
                        })
                    } else {
                        outcome
                    };
                    let native_reference = parameter_reference(case, &inventory, index);
                    let failure = outcome
                        .as_ref()
                        .err()
                        .and_then(|error| error.stage_failure());
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "qual_order_parameter": 1, "case": case["name"], "bind": bind,
                            "chunk_rows": chunk, "fusion": format!("{fusion:?}"),
                            "reference": reference, "native_reference": native_reference.as_ref(),
                            "parameter_role": case["role"],
                            "inferred_runtime_control": inferred_control,
                            "original_undeclared_executed": false,
                            "stage": failure.map(|error| format!("{:?}", error.stage())),
                            "layer": failure.map(|error| format!("{:?}", error.layer())),
                            "native_status": failure.and_then(|error| error.native_status()),
                            "native_error": outcome.as_ref().err().map(ToString::to_string),
                            "sqlstate": failure.and_then(|error| error.sqlstate()),
                        })
                    );
                    let check = |outcome| {
                        check_parameter_result(
                            &label,
                            outcome,
                            &generic["description"],
                            native_reference.as_ref(),
                            planning_error,
                            compiled
                                .as_ref()
                                .map(|compiled| compiled.plan.graph().result.fields.as_slice()),
                        )
                    };
                    check(outcome);
                    eprintln!("{PARAMETER_RUN}configured {label}");
                    let configured =
                        execute_local_file_query_configured(&request, bootstrap, &[], |config| {
                            config.select.fusion = fusion;
                            parameter_catalog(config, types);
                            config.parameters = parameters.clone();
                        });
                    check(configured);
                    if case["name"] == "parameter-pruned-projection" && index == 0 {
                        use cugeo_geometry_execution::file_query::ParameterValue;
                        for (kind, status) in
                            [(0, 20), (1, 20), (2, 6), (3, 7), (4, 7), (5, 7), (6, 8)]
                        {
                            let mut invalid = parameters.clone();
                            match kind {
                                0 => {
                                    invalid.pop();
                                }
                                1 => {
                                    let mut extra = invalid[1].clone();
                                    extra.name = "extra".into();
                                    invalid.push(extra);
                                }
                                2 => invalid.push(invalid[1].clone()),
                                3 => invalid[1].value = Some(ParameterValue::Int64(17)),
                                4 | 6 => {
                                    invalid[1].value_type.nullable = false;
                                    invalid[1].value = None;
                                }
                                5 => invalid[1].value_type.nullable = false,
                                _ => unreachable!(),
                            }
                            eprintln!("{PARAMETER_RUN}configured-invalid {label} {kind}");
                            let error = execute_local_file_query_configured(
                                &request,
                                bootstrap,
                                &[],
                                |config| {
                                    config.select.fusion = fusion;
                                    parameter_catalog(config, types);
                                    if kind == 6 {
                                        config.sql_catalog.parameters.insert(
                                            2,
                                            cugeo_geometry_plan::ValueType::int32(false),
                                        );
                                    }
                                    config.parameters = invalid;
                                },
                            )
                            .expect_err(&label);
                            let failure = error.stage_failure().unwrap();
                            assert_eq!(
                                failure.stage(),
                                cugeo_geometry_execution::file_query::FileQueryStage::Execution
                            );
                            assert_eq!(
                                failure.layer(),
                                cugeo_geometry_execution::file_query::RejectionLayer::Native
                            );
                            assert_eq!(
                                failure.native_status(),
                                Some(status),
                                "{label} invalid {kind}"
                            );
                            assert_eq!(failure.refusal_class(), None);
                            assert_eq!(failure.sqlstate(), None);
                        }
                    }
                    checked += 1;
                    *checked_by_role
                        .entry(case["role"].as_str().unwrap().to_owned())
                        .or_default() += 1;
                    eprintln!(
                        "{}",
                        serde_json::json!({"qual_order_parameter_checked": 1,
                        "case": case["name"], "bind": bind["name"], "chunk_rows": chunk,
                        "fusion": format!("{fusion:?}"), "disposition": "pass",
                        "inferred_runtime_control": inferred_control})
                    );
                }
                session.close();
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    assert_eq!(checked, expected_count);
    eprintln!(
        "{}",
        serde_json::json!({"qual_order_roles": checked_by_role})
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn parameter_qual_cost_matches_postgresql() {
    if std::env::var_os(PARAMETER_CHILD).is_some() {
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        qualify_parameters(&bootstrap);
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            PARAMETER_TEST,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(PARAMETER_CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .env_remove(CHUNK_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprint!("{stderr}");
    assert!(
        output.status.success(),
        "parameter child failed: {}",
        output.status
    );
    let mut identity = None;
    let mut split_one = false;
    let mut split_seven = false;
    let mut label = "";
    let mut prepared = false;
    let mut configured_split = [false; 2];
    let mut programs = 0;
    for line in stderr.lines() {
        if let Some(run) = line.strip_prefix(PARAMETER_RUN) {
            label = run;
            prepared = run.starts_with("prepared ");
            if prepared && run.contains("bind-0") {
                identity = None;
            }
        } else if line.starts_with('{') {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            // The native_program contract is documented in crates/execution/README.md.
            if prepared && value["stage"] == "native_program" {
                let first = identity.get_or_insert_with(|| value["identity"].clone());
                assert_eq!(
                    &value["identity"], first,
                    "{label}: native program changed across binds"
                );
                assert_eq!(value["reused"], !label.contains("bind-0"), "{label}");
                programs += 1;
            }
            if value["operator"] == "stage_program" && value["input_chunks"].as_u64().unwrap() > 1 {
                if prepared {
                    split_one |= label.contains("Some(\"1\")");
                    split_seven |= label.contains("Some(\"7\")");
                } else if label.starts_with("configured ") {
                    configured_split[0] |= label.contains("Some(\"1\")");
                    configured_split[1] |= label.contains("Some(\"7\")");
                }
            }
        }
    }
    assert!(programs > 0, "no native program executed");
    assert!(
        configured_split.into_iter().all(|split| split),
        "configured entry did not split at both widths"
    );
    assert!(
        split_one && split_seven,
        "no genuine split input at both requested widths"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn parameter_payloads_outlive_callers_and_rebinding() {
    use cugeo_geometry_execution::{
        data::HostColumnValues,
        file_query::{
            install_sql_sources, sql_source_assignments, BoundQuery, ParameterBinding,
            ParameterValue as P, ResultGeometryEncoding,
        },
        query_cli::{QuerySession, SessionMemory},
    };
    use cugeo_geometry_plan::ValueType;
    use serde_json::json;
    let cases = [
        (
            ValueType::boolean(true),
            "bool",
            16,
            vec![
                (Some(P::Boolean(true)), json!("t")),
                (Some(P::Boolean(false)), json!("f")),
                (None, json!(null)),
                (Some(P::Boolean(false)), json!("f")),
                (Some(P::Boolean(true)), json!("t")),
            ],
        ),
        (
            ValueType::int32(true),
            "int4",
            23,
            vec![
                (Some(P::Int32(i32::MIN)), json!(i32::MIN.to_string())),
                (Some(P::Int32(0)), json!("0")),
                (None, json!(null)),
                (Some(P::Int32(17)), json!("17")),
                (Some(P::Int32(-1)), json!("-1")),
            ],
        ),
        (
            ValueType::int64(true),
            "int8",
            20,
            vec![
                (Some(P::Int64(i64::MIN)), json!(i64::MIN.to_string())),
                (Some(P::Int64(0)), json!("0")),
                (None, json!(null)),
                (Some(P::Int64(i64::MAX)), json!(i64::MAX.to_string())),
                (Some(P::Int64(-1)), json!("-1")),
            ],
        ),
        (
            ValueType::float64(true),
            "float8",
            701,
            vec![
                (Some(P::Float64((-0.0_f64).to_bits())), json!("-0")),
                (Some(P::Float64(0)), json!("0")),
                (None, json!(null)),
                (Some(P::Float64(0x7ff8000000000042)), json!("NaN")),
                (Some(P::Float64(1.5_f64.to_bits())), json!("1.5")),
            ],
        ),
        (
            ValueType::text(true),
            "text",
            25,
            vec![
                (Some(P::Text("λ\tvalue".into())), json!("λ\tvalue")),
                (Some(P::Text(String::new())), json!("")),
                (None, json!(null)),
                (
                    Some(P::Text("different\r\n".into())),
                    json!("different\r\n"),
                ),
                (Some(P::Text("back\\slash".into())), json!("back\\slash")),
            ],
        ),
    ];
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let reference = &manifest["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "parameter-inferred")
        .unwrap()["observations"]["force_generic_plan"]["executions"][0];
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    std::env::remove_var(CHUNK_ROWS);
    for (value_type, name, oid, values) in cases {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut files = LocalFileCatalog::new();
            files.insert_file("qa", root().join("qa.parquet")).unwrap();
            let mut session = QuerySession::new(
                bootstrap.clone(),
                0,
                SessionMemory {
                    device_memory_limit_bytes: 4 * 1024 * 1024 * 1024,
                    ..SessionMemory::default()
                },
            )
            .unwrap()
            .with_select_options(SelectOptions {
                fusion,
                ..SelectOptions::default()
            });
            let mut compiled = None;
            let mut streams = Vec::new();
            for index in [0, 1, 2, 3, 4, 0, 1] {
                let (value, expected) = &values[index];
                let parameters = vec![ParameterBinding {
                    name: "1".into(),
                    value_type: value_type.clone(),
                    value: value.clone(),
                }];
                let stream = session.execute_compiled_chunked(
                    sql_source_assignments(&files).unwrap(),
                    ResultGeometryEncoding::Ewkb,
                    1,
                    |discovery, semantics, options| {
                        if compiled.is_none() {
                            let (mut catalog, _) = install_sql_sources(discovery, cugeo_geometry_sql::SqlCatalog {
                                semantics: semantics.clone(), ..cugeo_geometry_sql::SqlCatalog::default()
                            })?;
                            catalog.parameters.insert(1, value_type.clone());
                            catalog.parameter_types.insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name));
                            compiled = Some(match cugeo_geometry_sql::compile(
                                "SELECT $1 AS v, $1 AS again, ST_X(ST_GeomFromWKB(a.geom)) AS x FROM qa a JOIN qa b ON a.id = b.id", &catalog, &cugeo_geometry_sql::SqlLimits::default()
                            ) { cugeo_geometry_sql::CompileOutcome::Compiled(compiled) => compiled, failure => panic!("{name}: {failure:?}") });
                        }
                        let compiled = compiled.as_ref().unwrap();
                        Ok(BoundQuery {
                            plan: compiled.plan.clone(),
                            declarations: compiled.declarations.clone(),
                            semantics: semantics.clone(),
                            options: options.clone(),
                            parameters,
                        })
                    },
                ).unwrap();
                assert!(
                    stream.streamed(),
                    "{name}: retained batch delivery must remain lazy"
                );
                for chunk in [None, Some("1"), Some("7")] {
                    match chunk {
                        Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                        None => std::env::remove_var(CHUNK_ROWS),
                    }
                    let request = LocalFileQueryRequest {
                        sql: "SELECT $1 AS v, $1 AS again, ST_X(ST_GeomFromWKB(a.geom)) AS x FROM qa a JOIN qa b ON a.id = b.id".into(),
                        sql_path: root().join("manifest.json"), file_catalog: files.clone(),
                    };
                    let configured =
                        execute_local_file_query_configured(&request, &bootstrap, &[], |config| {
                            config.select.fusion = fusion;
                            config.sql_catalog.parameters.insert(1, value_type.clone());
                            config
                                .sql_catalog
                                .parameter_types
                                .insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name));
                            config.parameters = vec![ParameterBinding {
                                name: "1".into(),
                                value_type: value_type.clone(),
                                value: value.clone(),
                            }];
                        })
                        .unwrap();
                    assert_eq!(
                        configured
                            .columns()
                            .iter()
                            .map(|column| column.field().name.as_str())
                            .collect::<Vec<_>>(),
                        ["v", "again", "x"]
                    );
                    if let Some(P::Float64(bits)) = value {
                        let HostColumnValues::Float64(actual) = configured.columns()[0].values()
                        else {
                            panic!("Float64 result type")
                        };
                        assert!(actual.iter().all(|actual| actual.to_bits() == *bits));
                    }
                    let model: Vec<_> = reference["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|row| json!([expected, expected, row[2]]))
                        .collect();
                    let expected = reference_tsv(
                        &json!({"columns": [{"oid": oid}, {"oid": oid}, {"oid": 701}], "rows": model}),
                    );
                    let mut tsv = Vec::new();
                    write_tsv(&configured, &mut tsv).unwrap();
                    let text = String::from_utf8(tsv).unwrap();
                    assert_eq!(
                        rows(text.split_once('\n').unwrap().1),
                        rows(&expected),
                        "configured {name} {fusion:?} {chunk:?} bind {index}"
                    );
                    eprintln!(
                        "{}",
                        json!({"configured_parameter_lifetime": 1, "type": name, "fusion": format!("{fusion:?}"), "chunk_rows": chunk, "bind": index})
                    );
                }
                std::env::remove_var(CHUNK_ROWS);
                streams.push((index, expected.clone(), stream));
            }
            session.close();
            for (index, value, mut stream) in streams {
                let mut chunks = Vec::new();
                while let Some(chunk) = stream.read_chunk().unwrap() {
                    chunks.push(chunk);
                }
                assert!(
                    chunks.len() > 1,
                    "{name}: the result must have unread batches after admission"
                );
                drop(stream);
                let mut actual = String::new();
                for mut chunk in chunks {
                    let host = chunk.export_host().unwrap();
                    if let Some(P::Float64(bits)) = values[index].0 {
                        let HostColumnValues::Float64(actual) = host.columns()[0].values() else {
                            panic!("Float64 result type")
                        };
                        assert!(actual.iter().all(|value| value.to_bits() == bits));
                    }
                    let mut tsv = Vec::new();
                    write_tsv(&host, &mut tsv).unwrap();
                    let tsv = String::from_utf8(tsv).unwrap();
                    actual.push_str(tsv.split_once('\n').unwrap().1);
                }
                let rows_model: Vec<_> = reference["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| json!([value, value, row[2]]))
                    .collect();
                let expected = reference_tsv(
                    &json!({"columns": [{"oid": oid}, {"oid": oid}, {"oid": 701}], "rows": rows_model}),
                );
                assert_eq!(
                    rows(&actual),
                    rows(&expected),
                    "{name} {fusion:?} bind {index}"
                );
            }
            assert_eq!(session.retained_device_bytes(), (0, 0));
        }
    }
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn qual_order_matches_postgresql() {
    if std::env::var_os(CHILD).is_some() {
        child();
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            TEST,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .env_remove(CHUNK_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let value_errors = stderr
        .lines()
        .find_map(|line| line.strip_prefix(VALUE_ERRORS_MARK))
        .map(|count| count.parse::<usize>().unwrap());
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    eprintln!("{}", checked_evidence(&stderr));
    let mut seen: Vec<(String, Vec<u64>, Vec<serde_json::Value>, bool)> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new(), Vec::new(), false));
        } else if line == ERROR_MARK {
            let run = seen.last_mut().expect("an error before any run");
            assert!(!run.3, "duplicate error outcome");
            run.3 = true;
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let chunks = value["input_chunks"].as_u64().unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(chunks);
        } else if line.contains("\"stage\":\"result_schema\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            seen.last_mut()
                .expect("a schema line before any run")
                .2
                .push(value["columns"].clone());
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    let error_runs = seen.iter().filter(|run| run.3).count();
    let domain_error_runs = seen
        .iter()
        .zip(&expected)
        .filter(|(actual, run)| {
            actual.3
                && run
                    .1
                    .error
                    .as_ref()
                    .or(run.1.delivery_error.as_ref())
                    .is_some_and(ErrorCase::native_value_domain_error)
        })
        .count();
    assert_eq!(value_errors, Some(domain_error_runs), "{stderr}");
    for ((label, chunks, schemas, raised), (want, case, chunk_rows, _)) in
        seen.iter().zip(&expected)
    {
        assert_eq!(label, want);
        assert!(
            case.error.is_none() || *raised,
            "{label}: required error did not raise"
        );
        assert!(
            !*raised || case.error.is_some() || case.delivery_error.is_some(),
            "{label}: undeclared error"
        );
        if *raised {
            continue;
        }
        let expected_columns: Vec<_> = case
            .columns
            .as_ref()
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| serde_json::json!({"name": pair[0], "type": pair[1]}))
            .collect();
        assert_eq!(
            schemas.as_slice(),
            &[serde_json::json!(expected_columns)],
            "{label}: schema"
        );
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if case.prefix_limit && chunk_rows.is_some() {
            continue;
        }
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.chunks.contains(&chunk_rows.unwrap()) {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        } else if case.chunks.is_empty() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        }
    }
    eprintln!(
        "qual-order-checked {}",
        serde_json::json!({
            "runs": seen.len(), "error_runs": error_runs,
            "observed": seen.iter().map(|(label, chunks, schemas, raised)|
                serde_json::json!({"run": label, "input_chunks": chunks, "schemas": schemas, "error": raised}))
                .collect::<Vec<_>>()
        })
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn parameter_control_witnesses_match_generic_reference() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    std::env::remove_var(CHUNK_ROWS);
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let inventory: Vec<_> = ["parameters", "parameter_controls"]
        .into_iter()
        .flat_map(|key| manifest[key].as_array().unwrap())
        .collect();
    for case in manifest["parameter_controls"]
        .as_array()
        .expect("captured controls")
    {
        let generic = &case["observations"]["force_generic_plan"];
        assert_eq!(generic["profile"], "force_generic_plan");
        let types = generic["parameter_types"].as_array().unwrap();
        let mut files = LocalFileCatalog::new();
        for table in input_tables(&root()) {
            files
                .insert_file(&table, root().join(format!("{table}.parquet")))
                .unwrap();
        }
        let request = LocalFileQueryRequest {
            sql: case["sql"].as_str().unwrap().into(),
            sql_path: root().join("manifest.json"),
            file_catalog: files,
        };
        for (index, (bind, reference)) in case["values"]
            .as_array()
            .unwrap()
            .iter()
            .zip(generic["executions"].as_array().unwrap())
            .enumerate()
        {
            assert_eq!(bind["name"], reference["name"]);
            let outcome =
                execute_local_file_query_configured(&request, &bootstrap, &[], |config| {
                    parameter_catalog(config, types);
                    config.parameters = parameter_bindings(bind, types);
                });
            check_parameter_result(
                &format!("{} {}", case["name"], bind["name"]),
                outcome,
                &generic["description"],
                parameter_reference(case, &inventory, index).as_ref(),
                false,
                None,
            );
        }
    }
}
