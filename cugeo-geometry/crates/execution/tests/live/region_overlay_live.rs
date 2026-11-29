// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Per-row ST_Intersection, ST_Difference, ST_Union(a, b) and
//! ST_SymDifference through the public local-file path on the GPU, against
//! the pinned reference's rows (`tests/fixtures/reference-environment.json`).
//!
//! Refusals compare native status and class: `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`,
//! `unsupported_meaning` or `missing_capability`.
//! Polygon extraction and unary union also use stored SDK oracle rows.
//! A region table alone, and a region payload beside an equality join, are
//! also run as a stream.
//!
//! Text cells compare exactly. Areas compare to 1e-9 relative (the engine
//! sums rings in its own ring and part order). Geometry cells compare as
//! EWKB after normalizing what the overlay contract leaves open: each ring
//! starts at its least vertex, holes and parts are sorted; types, ring
//! orientation and vertex counts compare exactly, and each vertex is the
//! reference's or within the overlay contract's tolerance of it; an
//! aggregate union's cell (kind `u`) may instead match as a region
//! (`support/overlay_cells.rs`).

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use failure_codes::codes;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::failure_codes;
use crate::overlay_cells::same_cell;

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const STREAM_FAULT: &str = "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-overlay")
}

/// The computed Region Intersects/Contains corpus, over the root's inputs
/// and its own.
fn selected() -> PathBuf {
    root().join("selected-region")
}

struct Case {
    dir: PathBuf,
    name: String,
    kinds: Vec<u8>,
    ordered: bool,
    empty: bool,
    refusal: Option<Refusal>,
}

/// A refusal where PostgreSQL answers or raises: a part of its message, the
/// `CUGEO_GEOMETRY_CUDF_*` native status (`None` for a refusal before any native call), the
/// refusal class's record name (`None` for a non-refusal error) and, when
/// given, the query stage's record name.
struct Refusal {
    message: String,
    native_status: Option<String>,
    refusal_class: Option<String>,
    stage: Option<String>,
}

impl Refusal {
    fn parse(record: &serde_json::Value) -> Self {
        Self {
            message: record["message"].as_str().unwrap().to_owned(),
            native_status: record["native_status"].as_str().map(str::to_owned),
            refusal_class: record["refusal_class"].as_str().map(str::to_owned),
            stage: record["stage"].as_str().map(str::to_owned),
        }
    }
}

/// The cases of the manifest in `dir`, after checking every listed file's
/// hash and that every SQL file in `dir` is listed.
fn cases(dir: &Path) -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    for (name, hash) in manifest["sha256"].as_object().unwrap() {
        let data = fs::read(dir.join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(data)),
            hash.as_str().unwrap(),
            "{name}"
        );
    }
    let listed: std::collections::BTreeSet<_> = ["cases", "invalid"]
        .into_iter()
        .flat_map(|key| manifest[key].as_array().unwrap())
        .map(|case| format!("{}.sql", case["name"].as_str().unwrap()))
        .collect();
    let present = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter_map(|name| name.into_string().ok())
        .filter(|name| name.ends_with(".sql"))
        .collect();
    assert_eq!(listed, present, "every SQL case must be examined");
    let cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            dir: dir.to_owned(),
            name: case["name"].as_str().unwrap().to_owned(),
            kinds: case["kinds"].as_str().unwrap().bytes().collect(),
            ordered: case["ordered"].as_bool().unwrap(),
            empty: case["empty"].as_bool().unwrap_or(false),
            refusal: (!case["refusal"].is_null()).then(|| Refusal::parse(&case["refusal"])),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    cases
}

fn run(case: &Case, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> Result<String, String> {
    let result =
        execute(&case.dir, &case.name, bootstrap, fusion).map_err(|error| error.to_string())?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    Ok(tsv.split_once('\n').map_or("", |(_, body)| body).to_owned())
}

fn execute(
    dir: &Path,
    name: &str,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<cugeo_geometry_execution::grouped_request::GroupedHostResult, LocalFileQueryError> {
    execute_sql(
        dir,
        name,
        fs::read_to_string(dir.join(format!("{name}.sql"))).unwrap(),
        bootstrap,
        fusion,
    )
}

/// Runs `sql` with every Parquet file of the root and of `dir` (one of the
/// root's names in both: `dir`'s) registered as a table of its file stem.
fn execute_sql(
    dir: &Path,
    name: &str,
    sql: String,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<cugeo_geometry_execution::grouped_request::GroupedHostResult, LocalFileQueryError> {
    let sql_path = dir.join(format!("{name}.sql"));
    let mut tables = std::collections::BTreeMap::new();
    for directory in [root(), dir.to_owned()] {
        for entry in fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path
                .extension()
                .is_some_and(|extension| extension == "parquet")
            {
                let table = path.file_stem().unwrap().to_str().unwrap().to_owned();
                tables.insert(table, path);
            }
        }
    }
    let mut file_catalog = LocalFileCatalog::new();
    for (table, path) in tables {
        file_catalog.insert_file(&table, path).unwrap();
    }
    let request = LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )
}

/// Buffer at zero preserves these valid areal operands' point sets. The
/// retained reference rows establish this identity subcase only.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn computed_region_identity_joins_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let case = cases(&root())
        .into_iter()
        .find(|case| case.name == "spatial-join-overlaps")
        .unwrap();
    let source = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
    let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
    let sql = source
        .replace("ST_GeomFromWKB(a.g)", "ST_Buffer(ST_GeomFromWKB(a.g), 0.0)")
        .replace("ST_GeomFromWKB(b.g)", "ST_Buffer(ST_GeomFromWKB(b.g), 0.0)");
    let projected = "WITH a AS (SELECT id, ST_Buffer(ST_GeomFromWKB(g), 0.0) AS shape FROM ra WHERE id > 2 ORDER BY id DESC), b AS (SELECT id, ST_Buffer(ST_GeomFromWKB(g), 0.0) AS shape FROM rb WHERE id < 120 ORDER BY id DESC) ".to_owned()
        + &source.replace("ST_GeomFromWKB(a.g)", "a.shape")
            .replace("ST_GeomFromWKB(b.g)", "b.shape")
            .replace("FROM ra a JOIN rb b", "FROM a JOIN b");
    let filtered: String = expected
        .lines()
        .filter(|row| {
            let mut cells = row.split('\t');
            cells.next().unwrap().parse::<i64>().unwrap() > 2
                && cells.next().unwrap().parse::<i64>().unwrap() < 120
        })
        .flat_map(|row| [row, "\n"])
        .collect();
    for chunk in [None, Some("3")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (sql, expected) in [(&sql, &expected), (&projected, &filtered)] {
                let label = format!("computed region identity {fusion:?} chunk {chunk:?}");
                let result =
                    execute_sql(&root(), &case.name, sql.clone(), &bootstrap, fusion).unwrap();
                let mut actual = Vec::new();
                write_tsv(&result, &mut actual).unwrap();
                let actual = String::from_utf8(actual).unwrap();
                compare(&label, &case, actual.split_once('\n').unwrap().1, expected);
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// The public query API releases its context and file sources before return
/// (`query_cli::run_query`); its complete returned geometry rows remain readable.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn computed_region_results_outlive_sources() {
    let cases = cases(&root());
    let mut focused = [
        "computed-regions-prefix",
        "computed-regions-carried",
        "computed-regions-fanout",
        "computed-regions-nested",
        "computed-envelope-projected",
        "computed-envelope-fanout",
        "computed-envelope-nested",
    ]
    .map(|name| cases.iter().find(|case| case.name == name).expect(name))
    .to_vec();
    for kind in ["left", "semi", "anti"] {
        let selected: Vec<_> = cases
            .iter()
            .filter(|case| case.name.starts_with(&format!("computed-regions-{kind}-")))
            .collect();
        assert!(!selected.is_empty(), "no {kind} cases");
        focused.extend(selected);
    }
    check_cases(&focused, &[None, Some("3")]);
}

/// The overlap area of a constant beside a Point-layout operand, or of a
/// Point constant beside a region column, the constant on either side, over
/// dense and filtered frames: +0 where the column's row is present (EMPTY
/// included), NULL where it is NULL (`contracts/expressions.md`, "Overlap
/// areas"). The expected rows come from each input row's NULL state, read
/// without an overlap.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn constant_overlap_areas_follow_row_presence() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let constants = [
        "ST_GeomFromText('POINT(0 0)')",
        "ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))')",
    ];
    let frames = [
        ("join_points", ""),
        ("join_points", " WHERE p.id % 2 = 1"),
        ("rb", " WHERE p.id > 105"),
    ];
    let query = |text: &str| {
        let mut rows = Vec::new();
        for chunk in [None, Some("3")] {
            match chunk {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let result = execute_sql(
                    &root(),
                    "constant-overlap-areas",
                    text.to_owned(),
                    &bootstrap,
                    fusion,
                )
                .unwrap_or_else(|error| panic!("{text}: {error}"));
                let mut tsv = Vec::new();
                write_tsv(&result, &mut tsv).unwrap();
                let mut body: Vec<String> = String::from_utf8(tsv)
                    .unwrap()
                    .lines()
                    .skip(1)
                    .map(str::to_owned)
                    .collect();
                body.sort();
                rows.push((format!("{fusion:?} chunk {chunk:?}"), body));
            }
        }
        std::env::remove_var(CHUNK_ROWS);
        rows
    };
    for (table, filter) in frames {
        let model = format!(
            "SELECT p.id, CASE WHEN p.g IS NULL THEN NULL ELSE CAST(0 AS DOUBLE PRECISION) END AS a FROM {table} p{filter}"
        );
        let expected = query(&model).swap_remove(0).1;
        let null_rows = expected.iter().filter(|row| row.ends_with("\\N")).count();
        assert!(
            expected.len() > null_rows + 1 && (table == "rb" || null_rows > 0),
            "{model}: the frame needs present rows, and NULL rows where the table has them"
        );
        for constant in constants {
            if table == "rb" && constant.contains("POLYGON") {
                continue;
            }
            let column = "ST_GeomFromWKB(p.g)";
            for (left, right) in [(column, constant), (constant, column)] {
                let sql = format!(
                    "SELECT p.id, ST_Area(ST_Intersection({left}, {right})) AS a FROM {table} p{filter}"
                );
                for (label, actual) in query(&sql) {
                    assert_eq!(actual, expected, "{sql} ({label})");
                }
            }
        }
    }
}

/// Rows in order (ordered cases), else matched as a multiset: each expected
/// row takes the first unused actual row that matches it cell for cell.
fn compare(label: &str, case: &Case, actual: &str, expected: &str) {
    let actual: Vec<&str> = actual.lines().collect();
    let expected: Vec<&str> = expected.lines().collect();
    assert_eq!(
        expected.is_empty(),
        case.empty,
        "{label}: declared row presence"
    );
    assert_eq!(actual.len(), expected.len(), "{label}: {actual:#?}");
    let row_matches = |a: &str, e: &str| {
        let (cells, wanted): (Vec<&str>, Vec<&str>) =
            (a.split('\t').collect(), e.split('\t').collect());
        cells.len() == case.kinds.len()
            && cells.len() == wanted.len()
            && cells
                .iter()
                .zip(&wanted)
                .zip(&case.kinds)
                .all(|((a, e), kind)| same_cell(a, e, *kind))
    };
    if case.ordered {
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                row_matches(a, e),
                "{label} row {row}:\n  got  {a}\n  want {e}"
            );
        }
        return;
    }
    let mut used = vec![false; actual.len()];
    for e in &expected {
        let found = (0..actual.len()).find(|&i| !used[i] && row_matches(actual[i], e));
        let Some(i) = found else {
            panic!("{label}: no row matches\n  want {e}\n  got  {actual:#?}");
        };
        used[i] = true;
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn region_overlays_match_postgresql() {
    let cases = cases(&root());
    check_cases(
        &cases.iter().collect::<Vec<_>>(),
        &[None, Some("7"), Some("1")],
    );
}

fn check_cases(cases: &[&Case], chunks: &[Option<&str>]) {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for &chunk_rows in chunks {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                match &case.refusal {
                    Some(refusal) => {
                        let error =
                            execute(&case.dir, &case.name, &bootstrap, fusion).expect_err(&label);
                        assert_recorded_refusal(&label, &error, refusal);
                    }
                    None => {
                        let actual = run(case, &bootstrap, fusion)
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                        let expected =
                            fs::read_to_string(case.dir.join(format!("{}.tsv", case.name)))
                                .unwrap();
                        compare(&label, case, &actual, &expected);
                    }
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    bootstrap.trim_io_pinned_cache(0).unwrap();
}

/// The manifest's refusal codes and required message fragment.
fn assert_recorded_refusal(label: &str, error: &LocalFileQueryError, refusal: &Refusal) {
    assert_refusal(
        label,
        error,
        refusal.native_status.as_deref(),
        refusal.refusal_class.as_deref(),
    );
    if let Some(stage) = &refusal.stage {
        let codes = codes(error).unwrap_or_else(|| panic!("{label}: {error}"));
        assert_eq!(codes.stage.as_str(), stage, "{label}: {error}");
    }
    assert!(
        names(&error.to_string(), &refusal.message),
        "{label}: {error}"
    );
}

/// Whether `text` holds `words` as whole words: no letter or digit adjoins
/// either end, so a family name such as `Point` does not match `MultiPoint`.
fn names(text: &str, words: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    text.match_indices(words).any(|(at, _)| {
        !word(text[..at].chars().next_back()) && !word(text[at + words.len()..].chars().next())
    })
}

#[test]
fn refusal_messages_match_whole_family_names() {
    let refused =
        "intersection of row 3: an operand is a MultiPoint, not a Polygon or MultiPolygon";
    assert!(!names(refused, "Point"));
    assert!(names(refused, "MultiPoint"));
    assert!(names("an operand is a Point, not", "Point"));
    assert!(!names("an operand is a MultiLineString, not", "LineString"));
    assert!(names("an operand is a LineString, not", "LineString"));
}

/// A refusal decided by code: with `native_status`, the native layer's
/// status of that `CUGEO_GEOMETRY_CUDF_*` name; without, a planner or frontend refusal with
/// no native status; either of the refusal class whose record name is
/// `refusal_class`, or of no class when it is `None`.
fn assert_refusal(
    label: &str,
    error: &LocalFileQueryError,
    native_status: Option<&str>,
    refusal_class: Option<&str>,
) {
    let codes = codes(error).unwrap_or_else(|| panic!("{label}: {error}"));
    assert_eq!(codes.native_status, native_status, "{label}: {error}");
    assert_eq!(
        codes.layer == RejectionLayer::Native,
        native_status.is_some(),
        "{label}: {error}"
    );
    assert_eq!(
        codes.refusal_class.map(RefusalClass::as_str),
        refusal_class,
        "{label}: {error}"
    );
    if refusal_class == Some(RefusalClass::MissingCapability.as_str()) {
        assert_eq!(error.sqlstate(), Some("0A000"), "{label}: {error}");
    }
}

/// Per-row work over one region table alone (`ra`, Polygons and
/// MultiPolygons its Parquet statistics bound) streams that table: in 7-row
/// chunks a producer fault fails every such case, fused and forced generic,
/// so each one read the table as a stream, and in 2-row chunks each returns
/// PostgreSQL's rows; that includes a result that keeps the decoded
/// geometry of the rows a filter passes (`rows-geometry`). A region
/// self-join reads `ra` twice, so it needs the whole table: the same fault
/// leaves it untouched and it returns PostgreSQL's rows.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn single_table_region_reads_stream() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases(&root());
    let case = |name: &str| {
        cases
            .iter()
            .find(|case| case.name == name && case.refusal.is_none())
            .unwrap_or_else(|| panic!("{name}: no answered case"))
    };
    let streamed = [
        "rows-measures",
        "rows-filtered-by-constant",
        "rows-geometry",
        "rows-ordered",
        "rows-grouped",
        "constant-operand",
        "self-difference",
    ];
    let whole = ["self-join-overlaps", "self-join-overlaps-ordered"];
    let expected =
        |case: &Case| fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        std::env::set_var(CHUNK_ROWS, "7");
        std::env::set_var(STREAM_FAULT, "producer-error");
        for name in streamed {
            let label = format!("{name} {fusion:?} 7-row chunks, producer fault");
            let error = execute(&root(), name, &bootstrap, fusion).expect_err(&label);
            assert!(
                error
                    .to_string()
                    .contains("injected streamed producer failure"),
                "{label}: {error}"
            );
        }
        for name in whole {
            let label = format!("{name} {fusion:?} 7-row chunks, producer fault");
            let actual = run(case(name), &bootstrap, fusion)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            compare(&label, case(name), &actual, &expected(case(name)));
        }
        std::env::remove_var(STREAM_FAULT);
        std::env::set_var(CHUNK_ROWS, "2");
        for name in streamed {
            let label = format!("{name} {fusion:?} 2-row chunks");
            let actual = run(case(name), &bootstrap, fusion)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            compare(&label, case(name), &actual, &expected(case(name)));
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// A region table whose region column only feeds a computed payload
/// (`ST_Envelope`) beside an equality join to a Point table, under a
/// computed region×region join, streams as the largest Read (`ra`, 21 rows,
/// beside 15 Points and 7 lots): in 7-row chunks a producer fault fails the
/// inner and the LEFT case, fused and forced generic, and in 7-row chunks
/// both return PostgreSQL's rows, the duplicated Point id's pairs and the
/// LEFT case's NULL and EMPTY payloads among them.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn region_payload_beside_an_equality_join_streams() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases(&root());
    for name in ["zone-stream-pairs", "zone-stream-left"] {
        let case = cases
            .iter()
            .find(|case| case.name == name && case.refusal.is_none())
            .unwrap_or_else(|| panic!("{name}: no answered case"));
        let expected = fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            std::env::set_var(CHUNK_ROWS, "7");
            std::env::set_var(STREAM_FAULT, "producer-error");
            let label = format!("{name} {fusion:?} 7-row chunks, producer fault");
            let error = execute(&root(), name, &bootstrap, fusion).expect_err(&label);
            assert!(
                error
                    .to_string()
                    .contains("injected streamed producer failure"),
                "{label}: {error}"
            );
            std::env::remove_var(STREAM_FAULT);
            let label = format!("{name} {fusion:?} 7-row chunks");
            let actual =
                run(case, &bootstrap, fusion).unwrap_or_else(|error| panic!("{label}: {error}"));
            compare(&label, case, &actual, &expected);
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// Overlays of invalid operands, on which PostgreSQL raises (the manifest's
/// SQLSTATE, XX000): every run is refused in the native layer with
/// `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`, a missing capability a host may route to PostgreSQL,
/// fused and forced generic (an overlap area measured without the overlay
/// for the self-join), read whole and in 2-row chunks.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn invalid_operands_are_refused() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let invalid = manifest["invalid"].as_array().unwrap();
    assert_eq!(invalid.len(), 3);
    for chunk_rows in [None, Some("2")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in invalid {
            assert_eq!(case["sqlstate"], "XX000");
            let name = case["name"].as_str().unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                let error = execute(&root(), name, &bootstrap, fusion).expect_err(&label);
                assert_refusal(
                    &label,
                    &error,
                    Some("CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH"),
                    Some(RefusalClass::MissingCapability.as_str()),
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// Computed Region ST_Intersects, ST_Contains and ST_Within, each operand
/// order, as result columns and filters over one table's rows and over the
/// pairs of an OR-keyed join fanned out by a third input, projected, through
/// a CTE and carried through an ordered LIMIT; against overlapping, self and
/// near-miss operands with Buffer distances 0 and 0.1; ST_Within of a Point
/// or region column, NULL and EMPTY rows included, against its own Buffer; a
/// Buffer CTE shared by an EXISTS consumer read through a scalar subquery
/// and a row consumer; behind CASE, AND and OR guards that keep a raising
/// operand off every row; over no rows; the numeric envelope the SDK
/// refuses; and guarded mixed-SRID operands decoded from EWKB. Every
/// manifest case runs whole and in 7-row chunks, fused and forced generic.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn selected_region_predicates_match_postgresql() {
    let cases = cases(&selected());
    check_cases(
        &cases
            .iter()
            .filter(|case| !case.name.starts_with("computed-families-"))
            .collect::<Vec<_>>(),
        &[None, Some("7")],
    );
}

/// Mixed-family intersection results pair without a type filter, with a
/// polygonal filter, and with Point operands; their polygonal rows are
/// overlaid with the masks, and the overlay of a Point row is refused naming
/// its family. Compare full reference rows, including duplicate payloads, NULL
/// and EMPTY, across scan chunks and fusion.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn computed_pair_families_match_postgresql() {
    let cases = cases(&selected());
    let focused: Vec<_> = cases
        .iter()
        .filter(|case| case.name.starts_with("computed-families-"))
        .collect();
    assert!(!focused.is_empty(), "no computed family cases");
    check_cases(&focused, &[None, Some("7"), Some("1")]);
}

/// The selected-region queries on which PostgreSQL raises, each demanding
/// the raising operand on one row (mixed SRIDs, a non-finite Buffer
/// distance, an overflowing distance), whole and in 7-row chunks, fused and
/// forced generic. Each run fails in execution with a native status and the
/// manifest's exact SQLSTATE, without a refusal class.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn selected_region_demanded_errors_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    cases(&selected());
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(selected().join("manifest.json")).unwrap())
            .unwrap();
    let invalid = manifest["invalid"].as_array().unwrap();
    assert!(!invalid.is_empty(), "the manifest lists no raising case");
    for chunk_rows in [None, Some("7")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in invalid {
            let name = case["name"].as_str().unwrap();
            let expected = case["sqlstate"].as_str().unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                let error = execute(&selected(), name, &bootstrap, fusion).expect_err(&label);
                let codes = codes(&error).unwrap_or_else(|| panic!("{label}: {error}"));
                assert_eq!(
                    (codes.stage, codes.layer, codes.refusal_class),
                    (FileQueryStage::Execution, RejectionLayer::Native, None),
                    "{label}: {error}"
                );
                assert!(codes.native_status.is_some(), "{label}: {error}");
                if name.starts_with("demand-crs-") {
                    assert_eq!(
                        codes.native_status,
                        Some("CUGEO_GEOMETRY_CUDF_MIXED_SRID"),
                        "{label}: {error}"
                    );
                }
                assert_eq!(error.sqlstate(), Some(expected), "{label}: {error}");
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn collection_extract_stored_oracles_and_registered_results() {
    use cugeo_geometry_execution::{
        file_query::ResultGeometryEncoding,
        query_cli::{QuerySession, SessionMemory},
        source::{CsvGeometry, CsvSourceOptions, FileRelation},
    };
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures/collection-extract");
    let cases: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("cases.json")).unwrap()).unwrap();
    let directory =
        std::env::temp_dir().join(format!("collection-extract-sql-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap();
    let mut checked = 0;
    for case in cases.as_array().unwrap() {
        // The composed NaN centroid cannot be transported as WKB: decoding a
        // NaN Point reads it as EMPTY.
        if case["name"] == "point_nan_centroid" {
            continue;
        }
        let expected_geometry = case["polygon"]
            .as_str()
            .unwrap_or("\\N")
            .to_ascii_uppercase();
        for order in ["ndr", "xdr"] {
            let input = case[order].as_str().unwrap_or("");
            let path = directory.join(format!("{}-{order}.csv", case["name"].as_str().unwrap()));
            fs::write(&path, format!("id,wkb\n1,{input}\n2,{input}\n3,\n")).unwrap();
            let mut files = LocalFileCatalog::new();
            files
                .insert_csv(
                    "shapes",
                    &path,
                    CsvSourceOptions::new(
                        CsvGeometry::HexWkb {
                            column: "wkb".into(),
                        },
                        case["srid"].as_i64().unwrap_or(0) as i32,
                    ),
                )
                .unwrap();
            let sql = "SELECT id, ST_CollectionExtract(ST_GeomFromWKB(geometry), 3) AS g FROM shapes ORDER BY id DESC";
            let result = session.execute(sql, &files, ResultGeometryEncoding::Ewkb);
            if case["zmflag"].as_u64().unwrap_or(0) != 0 {
                let error = result
                    .err()
                    .expect("the native loader requires XY geometry");
                assert_refusal(
                    case["name"].as_str().unwrap(),
                    &error,
                    Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
                    Some("missing_capability"),
                );
                checked += 1;
                continue;
            }
            let mut result = result.unwrap();
            let expected = format!("3\t\\N\n2\t{expected_geometry}\n1\t{expected_geometry}\n");
            let mut bytes = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut bytes).unwrap();
            let actual = String::from_utf8(bytes).unwrap();
            assert_eq!(
                actual.split_once('\n').unwrap().1,
                expected,
                "{} {order}",
                case["name"]
            );
            let mut null_selector = session
                .execute(
                    "SELECT id, ST_CollectionExtract(ST_GeomFromWKB(geometry), NULL::integer) AS g FROM shapes ORDER BY id DESC",
                    &files,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let mut bytes = Vec::new();
            write_tsv(&null_selector.export_host().unwrap(), &mut bytes).unwrap();
            assert_eq!(
                String::from_utf8(bytes)
                    .unwrap()
                    .split_once('\n')
                    .unwrap()
                    .1,
                "3\t\\N\n2\t\\N\n1\t\\N\n",
                "NULL selector {} {order}",
                case["name"]
            );
            if matches!(
                case["family"].as_str(),
                Some("ST_GeometryCollection" | "ST_Polygon")
            ) {
                for expression in [
                    "CASE WHEN GeometryType(ST_GeomFromWKB(geometry)) = 'GEOMETRYCOLLECTION' THEN ST_CollectionExtract(ST_GeomFromWKB(geometry), 3) ELSE ST_GeomFromWKB(geometry) END",
                    "CASE WHEN GeometryType(ST_GeomFromWKB(geometry)) = 'GEOMETRYCOLLECTION' OR id = 1 THEN ST_CollectionExtract(ST_GeomFromWKB(geometry), 3) ELSE ST_GeomFromWKB(geometry) END",
                    "COALESCE(ST_CollectionExtract(ST_GeomFromWKB(geometry), 3), ST_GeomFromWKB(geometry))",
                ] {
                    let mut conditional = session.execute(
                    &format!("SELECT id, {expression} AS g FROM shapes ORDER BY id DESC"),
                    &files, ResultGeometryEncoding::Ewkb).unwrap();
                    let mut bytes = Vec::new();
                    write_tsv(&conditional.export_host().unwrap(), &mut bytes).unwrap();
                    let actual = String::from_utf8(bytes).unwrap();
                    assert_eq!(
                        actual.split_once('\n').unwrap().1,
                        expected,
                        "insurance guard {expression} {} {order}",
                        case["name"]
                    );
                }
            }
            result = session
                .execute(sql, &files, ResultGeometryEncoding::IsoWkb)
                .unwrap();
            let registered = session.register_result(&result, &[]).unwrap();
            drop(result);
            let mut held = LocalFileCatalog::new();
            held.insert_registered(FileRelation::new("held").unwrap(), registered)
                .unwrap();
            let mut nested = session
                .execute(
                    "SELECT id, ST_CollectionExtract(ST_GeomFromWKB(g), 3) AS g FROM held ORDER BY id DESC",
                    &held,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let mut bytes = Vec::new();
            write_tsv(&nested.export_host().unwrap(), &mut bytes).unwrap();
            let actual = String::from_utf8(bytes).unwrap();
            assert_eq!(
                actual.split_once('\n').unwrap().1,
                expected,
                "{} {order}",
                case["name"]
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn collection_extract_retained_mixed_overlay() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/pilot-workflows/parcel");
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let overlay = "ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(c.geometry), ST_GeomFromWKB(z.geometry)), 3)";
    let sql = format!("SELECT c.parcel_id, z.zone_id, z.zone_type, {overlay} AS g FROM clipped c JOIN zones z ON ST_Intersects(ST_GeomFromWKB(c.geometry), ST_GeomFromWKB(z.geometry)) WHERE NOT ST_IsEmpty({overlay})");
    let mut files = LocalFileCatalog::new();
    for (table, name) in [
        ("clipped", "mixed-clipped.parquet"),
        ("zones", "zones_mixed.parquet"),
        ("expected", "mixed-overlay.parquet"),
    ] {
        files.insert_file(table, fixture.join(name)).unwrap();
    }
    let descriptor = Case {
        dir: fixture.clone(),
        name: "retained-mixed-overlay".into(),
        kinds: b"iiig".to_vec(),
        ordered: false,
        empty: false,
        refusal: None,
    };
    let run = |sql: &str, fusion| {
        let request = LocalFileQueryRequest {
            sql: sql.into(),
            sql_path: fixture.join("complete.sql"),
            file_catalog: files.clone(),
        };
        let result = execute_local_file_query_with_options(
            &request,
            &bootstrap,
            &[],
            SelectOptions {
                fusion,
                ..SelectOptions::default()
            },
            &UniqueKeys::new(),
            0,
            None,
        )
        .unwrap();
        let mut bytes = Vec::new();
        write_tsv(&result, &mut bytes).unwrap();
        String::from_utf8(bytes)
            .unwrap()
            .split_once('\n')
            .unwrap()
            .1
            .to_owned()
    };
    let expected = run(
        "SELECT parcel_id, zone_id, zone_type, ST_GeomFromWKB(geometry) FROM expected",
        Fusion::Enabled,
    );
    for chunk in [None, Some("1"), Some("7")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            compare(
                "retained mixed overlay",
                &descriptor,
                &run(&sql, fusion),
                &expected,
            );
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, CUGEO_GEOMETRY_CUDF_EXTRACTION_READBACKS; run tools/live_tests.py"]
fn collection_extract_calls_are_stream_ordered() {
    use cugeo_geometry_execution::{
        file_query::ResultGeometryEncoding,
        query_cli::{QuerySession, SessionMemory},
    };
    // contracts/expressions.md: extraction calls do not read or wait on the
    // host; the merge may inspect each pending page once.
    let process = libloading::os::unix::Library::this();
    let counters = unsafe {
        process.get::<unsafe extern "C" fn(*mut u64, bool)>(
            b"cugeo_geometry_cudf_test_extraction_readbacks\0",
        )
    }
    .expect("run with the extraction readback interposer preloaded");
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures/collection-extract/cases.json");
    let cases: serde_json::Value = serde_json::from_slice(&fs::read(&fixture).unwrap()).unwrap();
    let case = cases
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "polygon")
        .unwrap();
    let want = case["polygon"].as_str().unwrap().to_ascii_uppercase();
    let rows = 512;
    let mut files = LocalFileCatalog::new();
    for table in ["shapes", "labels"] {
        files
            .insert_file(
                table,
                fixture
                    .parent()
                    .unwrap()
                    .join(format!("paged-{table}.parquet")),
            )
            .unwrap();
    }
    std::env::set_var(CHUNK_ROWS, "8");
    // The interposer counts the process's copies and waits: under a limit
    // below 8 GiB a streamed chunk fills its share, so the scan reads no
    // chunk ahead on another thread during an extraction call.
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 4 << 30,
            ..SessionMemory::default()
        },
    )
    .unwrap();
    for (depth, expression) in [
        (1, "ST_CollectionExtract(ST_GeomFromWKB(s.geometry),3)"),
        (
            2,
            "ST_CollectionExtract(ST_CollectionExtract(ST_GeomFromWKB(s.geometry),3),3)",
        ),
    ] {
        let mut counts = [0; 8];
        unsafe {
            counters(counts.as_mut_ptr(), true);
        }
        let sql = format!(
            "SELECT s.id, {expression} AS g FROM shapes s JOIN labels l \
        ON ST_Intersects(ST_GeomFromWKB(s.geometry), ST_GeomFromWKB(l.geometry))"
        );
        let mut result = session
            .execute(&sql, &files, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let mut bytes = Vec::new();
        write_tsv(&result.export_host().unwrap(), &mut bytes).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let mut got: Vec<_> = text.lines().skip(1).map(str::to_owned).collect();
        let mut expected: Vec<_> = (0..rows).map(|id| format!("{id}\t{want}")).collect();
        got.sort();
        expected.sort();
        assert_eq!(
            got, expected,
            "every page matches the stored PostGIS row, including multiplicity"
        );
        unsafe {
            counters(counts.as_mut_ptr(), false);
        }
        eprintln!("extraction readbacks: {counts:?}");
        assert_eq!(
            counts[0],
            depth * rows / 8,
            "the requested 64 extraction pages ran"
        );
        assert!(
            counts[7] == 0 || counts[7] == counts[0],
            "pending handles stay uninspected until the batch consumer"
        );
        assert_eq!(
            &counts[1..4],
            &[0, 0, 0],
            "extraction calls submit no host reads, waits or downloaded bytes"
        );
        let pages = rows / 8;
        assert!(
            counts[4] <= pages && counts[5] <= pages,
            "the merge reads and waits at most once per page: {counts:?}"
        );
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn unary_union_direct_and_extracted_components() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures");
    let corpus = fs::read_to_string(fixture.join("region-union-oracle.tsv")).unwrap();
    let directory = std::env::temp_dir().join(format!("unary-union-sql-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut direct = String::from("id,wkb\n0,\n");
    let mut mixed = direct.clone();
    let mut expected = String::from("0\t\\N\t\\N\n");
    for (index, line) in corpus.lines().skip(1).enumerate() {
        let cells: Vec<_> = line.split('\t').collect();
        assert_eq!(cells.len(), 6);
        for id in [index * 2 + 1, index * 2 + 2] {
            direct.push_str(&format!("{id},{}\n", cells[1]));
            // A collection containing this MultiPolygon has the same polygon
            // components; extraction's copying contract preserves that input.
            let input = if id % 2 == 0 {
                cells[2].to_owned()
            } else {
                format!("010700000001000000{}", cells[1])
            };
            mixed.push_str(&format!("{id},{input}\n"));
            expected.push_str(&format!("{id}\t{}\t{}\n", cells[2], cells[3]));
        }
    }
    assert!(expected.lines().count() > 1);
    let descriptor = Case {
        dir: fixture,
        name: "unary-union".into(),
        kinds: b"iga".to_vec(),
        ordered: false,
        empty: false,
        refusal: None,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for (name, csv, expression) in [
        ("direct", direct.as_str(), "ST_UnaryUnion(ST_GeomFromWKB(geometry))"),
        ("extracted", mixed.as_str(), "ST_UnaryUnion(ST_CollectionExtract(ST_GeomFromWKB(geometry), 3))"),
        ("conditional", mixed.as_str(), "CASE WHEN ST_GeometryType(ST_GeomFromWKB(geometry)) = 'ST_GeometryCollection' THEN ST_UnaryUnion(ST_CollectionExtract(ST_GeomFromWKB(geometry), 3)) ELSE ST_GeomFromWKB(geometry) END"),
    ] {
        let path = directory.join(format!("{name}.csv"));
        fs::write(&path, csv).unwrap();
        let parquet = path.with_extension("parquet");
        let converted = std::process::Command::new("uv")
            .args(["run", "--no-sync", "python", "-c", r#"
import csv, sys, pyarrow as pa, pyarrow.parquet as pq
with open(sys.argv[1]) as source:
    rows = list(csv.DictReader(source))
pq.write_table(pa.table({"id": pa.array([int(r["id"]) for r in rows], pa.int64()),
                        "geometry": pa.array([bytes.fromhex(r["wkb"]) if r["wkb"] else None for r in rows], pa.binary())}), sys.argv[2], row_group_size=7)
"#])
            .arg(&path).arg(&parquet)
            .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .output().unwrap();
        assert!(converted.status.success(), "{}", String::from_utf8_lossy(&converted.stderr));
        let mut files = LocalFileCatalog::new();
        files.insert_file("shapes", &parquet).unwrap();
        let request = LocalFileQueryRequest {
            sql: format!("WITH x AS (SELECT id, {expression} AS g FROM shapes) SELECT id, g, ST_Area(g) FROM x ORDER BY id DESC"),
            sql_path: path, file_catalog: files,
        };
        for chunk in ["0", "1", "7"] {
            if chunk == "0" { std::env::remove_var(CHUNK_ROWS); } else { std::env::set_var(CHUNK_ROWS, chunk); }
            for fusion in [Fusion::default(), Fusion::Disabled] {
                let result = execute_local_file_query_with_options(&request, &bootstrap, &[], SelectOptions { fusion, ..Default::default() }, &UniqueKeys::new(), 0, None).unwrap();
                let mut bytes = Vec::new();
                write_tsv(&result, &mut bytes).unwrap();
                compare(&format!("{name} chunk {chunk}"), &descriptor, String::from_utf8(bytes).unwrap().split_once('\n').unwrap().1, &expected);
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn unary_union_typed_states_and_case_errors() {
    use cugeo_geometry_execution::{
        file_query::ResultGeometryEncoding,
        query_cli::{QuerySession, SessionMemory},
        source::{CsvGeometry, CsvSourceOptions},
    };
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures");
    let directory = std::env::temp_dir().join(format!("unary-union-states-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap();
    let mut checked = 0;
    // Records whose outcome depends on the order of equal STR keys expect
    // their observation under cuGeo's order (contracts/region-union.md).
    let divergences: std::collections::HashMap<String, String> =
        fs::read_to_string(fixture.join("scalar-unary-union-divergences.tsv"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| {
                (
                    line.split('\t').next().unwrap().to_string(),
                    line.to_string(),
                )
            })
            .collect();
    assert!(!divergences.is_empty());
    // Supplement answers whose near-coincident input vertices cuGeo
    // represents by other copies than the reference: same rings, each vertex
    // within S / 1e12 of the reference's (contracts/region-union.md,
    // "Tolerance noder"; the SDK tests' list is unary_union_fixture.hpp's).
    const SNAP_ORDER: [&str; 6] = [
        "floating-near-parallel-triangles",
        "floating-near-parallel-triangles-axis-exchanged",
        "floating-near-parallel-triangles-swapped",
        "floating-vertex-chain-2",
        "floating-vertex-chain-4",
        "floating-vertex-chain-5",
    ];
    let mut snap_ordered = 0;
    let mut diverged = 0;
    for corpus in [
        "scalar-unary-union-oracle.tsv",
        "scalar-unary-union-supplement.tsv",
    ] {
        let text = fs::read_to_string(fixture.join(corpus)).unwrap();
        for line in text.lines().skip(1) {
            let line = match divergences.get(line.split('\t').next().unwrap()) {
                Some(divergence) => {
                    diverged += 1;
                    divergence.as_str()
                }
                None => line,
            };
            let row: Vec<_> = line.split('\t').collect();
            assert_eq!(row.len(), 17);
            if row[1].contains(" Z") || row[1].contains(" M") {
                continue;
            }
            let input = if row[3] == "NULL" { "" } else { row[3] };
            let path = directory.join(format!("{corpus}-{}.csv", row[0]));
            fs::write(&path, format!("id,wkb\n1,{input}\n2,\n")).unwrap();
            let mut files = LocalFileCatalog::new();
            files
                .insert_csv(
                    "shapes",
                    &path,
                    CsvSourceOptions::new(
                        CsvGeometry::HexWkb {
                            column: "wkb".into(),
                        },
                        row[2].parse().unwrap(),
                    ),
                )
                .unwrap();
            let result = session.execute(
                "SELECT id, g, ST_SRID(g), ST_IsEmpty(g) FROM (SELECT id, ST_UnaryUnion(ST_GeomFromWKB(geometry)) AS g FROM shapes) x ORDER BY id",
                &files,
                ResultGeometryEncoding::Ewkb,
            );
            if row[4] == "error" {
                let error = result.err().expect(row[0]);
                assert_eq!(
                    codes(&error).unwrap().native_status,
                    Some("CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED"),
                    "{}",
                    row[0]
                );
                assert_eq!(error.sqlstate(), Some(row[5]), "{}", row[0]);
                let mut guarded = session.execute("SELECT id, CASE WHEN id = 2 THEN ST_UnaryUnion(ST_GeomFromWKB(geometry)) ELSE ST_GeomFromWKB(geometry) END AS g FROM shapes ORDER BY id", &files, ResultGeometryEncoding::Ewkb).unwrap();
                let mut bytes = Vec::new();
                write_tsv(&guarded.export_host().unwrap(), &mut bytes).unwrap();
                assert_eq!(
                    String::from_utf8(bytes)
                        .unwrap()
                        .split_once('\n')
                        .unwrap()
                        .1,
                    format!("1\t{}\n2\t\\N\n", row[3].to_ascii_uppercase()),
                    "{}",
                    row[0]
                );
            } else {
                let mut result = result.unwrap_or_else(|error| panic!("{}: {error}", row[0]));
                let mut bytes = Vec::new();
                write_tsv(&result.export_host().unwrap(), &mut bytes).unwrap();
                let expected = if row[7] == "NULL" { "\\N" } else { row[7] }.to_ascii_uppercase();
                let descriptor = Case {
                    dir: fixture.clone(),
                    name: row[0].into(),
                    kinds: if SNAP_ORDER.contains(&row[0]) {
                        snap_ordered += 1;
                        b"isib".to_vec()
                    } else {
                        b"igib".to_vec()
                    },
                    ordered: true,
                    empty: false,
                    refusal: None,
                };
                compare(
                    row[0],
                    &descriptor,
                    String::from_utf8(bytes)
                        .unwrap()
                        .split_once('\n')
                        .unwrap()
                        .1,
                    &format!(
                        "1\t{expected}\t{}\t{}\n2\t\\N\t\\N\t\\N\n",
                        if row[11] == "NULL" { "\\N" } else { row[11] },
                        match row[10] {
                            "t" => "true",
                            "f" => "false",
                            _ => "\\N",
                        }
                    ),
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
    assert_eq!(diverged, divergences.len());
    assert_eq!(
        snap_ordered,
        SNAP_ORDER.len(),
        "every snap-order record is an answer"
    );
    fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn unary_union_refusals_and_computed_case() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases(&root())
        .into_iter()
        .filter(|case| case.name.starts_with("unary-union-"))
        .collect();
    assert!(!cases.is_empty());
    for chunk in [None, Some("1"), Some("7")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} {chunk:?}", case.name);
                if let Some(refusal) = &case.refusal {
                    let error =
                        execute(&case.dir, &case.name, &bootstrap, fusion).expect_err(&label);
                    assert_recorded_refusal(&label, &error, refusal);
                    assert_eq!(error.sqlstate(), Some("0A000"), "{label}: {error}");
                } else {
                    let actual = run(case, &bootstrap, fusion)
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    let expected =
                        fs::read_to_string(case.dir.join(format!("{}.tsv", case.name))).unwrap();
                    compare(&label, case, &actual, &expected);
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}
