// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Invalid polygons from SQL through the public local-file path on the GPU,
//! against the reference answers frozen in `backends/cuda/tests/validity`,
//! on the default route and forced generic,
//! read whole and in small scan chunks. CSV sources load the rows with no
//! validity evidence (MISSING), so no query depends on a VALID declaration.
//! Shapes and probes load as hexadecimal WKB built from the fixture's rings.
//!
//! Polygon/polygon joins for ST_Intersects, ST_Contains, ST_Within,
//! ST_Covers, ST_CoveredBy and ST_Touches in both argument orders;
//! ST_Intersects with each probe as a literal; Point/polygon joins over the
//! 4,225-Point grid, as a Point column and as the Point rows of a column that
//! also holds a Polygon; per-row ST_Area, ST_NPoints, ST_XMin..ST_YMax and
//! ST_Envelope; and ST_Distance of every distance Point and shape. A pair
//! answer listed in
//! `backends/cuda/tests/sdk/validity_known_differences.tsv` is
//! expected to differ from the fixture (`contracts/validity.md`). Does not
//! own: the fixture, its generator or the SDK's own test
//! (`backends/cuda/tests/sdk/validity_fixture.cpp`).
//!
//! Results compare as full row bags: some shapes and probes are loaded more
//! than once (`COPIES`), so each of their answers is expected that many
//! times. A distance compares within the distance band of
//! `distance_band.rs`, at S the largest coordinate magnitude of a shape or
//! a distance Point; every other value compares exactly. The fixture holds
//! PostgreSQL's shortest round-trip float8 text, and NULL as empty text.

use crate::distance_band::{canonical, Band};
use cugeo_geometry_execution::{
    data::HostColumnValues,
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs, iter,
    path::{Path, PathBuf},
};

/// Overrides the rows per scan chunk.
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn sdk_tests() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../backends/cuda/tests")
}

/// The rows of a fixture TSV after its header.
fn table(path: &Path) -> Vec<Vec<String>> {
    let text = fs::read_to_string(path).unwrap_or_else(|error| panic!("{path:?}: {error}"));
    let rows: Vec<Vec<String>> = text
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect();
    assert!(!rows.is_empty(), "{path:?} has no rows");
    rows
}

fn fixture(name: &str) -> Vec<Vec<String>> {
    table(&sdk_tests().join("validity").join(name))
}

/// Shape and probe ids loaded this many times (ids are unique across the
/// two tables).
const COPIES: [(i64, usize); 3] = [(7, 2), (19, 3), (101, 2)];

/// How many times the shape or probe `id` is loaded.
fn copies(id: i64) -> usize {
    COPIES
        .iter()
        .find(|(copied, _)| *copied == id)
        .map_or(1, |(_, count)| *count)
}

/// S of the distance band: the largest coordinate magnitude of a shape or a
/// distance Point.
fn distance_scale() -> f64 {
    let shapes: Vec<f64> = fixture("shapes.tsv")
        .iter()
        .flat_map(|row| {
            row[3]
                .split(['|', ';', ',', ' '])
                .filter(|ordinate| !ordinate.is_empty())
                .map(|ordinate| ordinate.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    let points: Vec<f64> = fixture("points.tsv")
        .iter()
        .filter(|row| row[0] == "distance")
        .flat_map(|row| [row[2].parse::<f64>().unwrap(), row[3].parse().unwrap()])
        .collect();
    shapes
        .into_iter()
        .chain(points)
        .map(f64::abs)
        .fold(0.0, f64::max)
}

/// The id of the Polygon row of the mixed column, far from every shape.
const MIXED_POLYGON: i64 = 100_000;

/// Little-endian hexadecimal WKB of a fixture row: a Polygon, or a
/// MultiPolygon when `multi`, from its `rings` text (parts `|`, rings `;`,
/// vertices `,`, ordinates ` `; an empty part is an EMPTY Polygon).
fn hex_wkb(multi: bool, rings: &str) -> String {
    fn polygon(bytes: &mut Vec<u8>, part: &str) {
        let rings: Vec<&str> = part.split(';').filter(|ring| !ring.is_empty()).collect();
        bytes.push(1);
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((rings.len() as u32).to_le_bytes());
        for ring in rings {
            let vertices: Vec<&str> = ring.split(',').collect();
            bytes.extend((vertices.len() as u32).to_le_bytes());
            for vertex in vertices {
                for ordinate in vertex.split(' ') {
                    bytes.extend(ordinate.parse::<f64>().unwrap().to_le_bytes());
                }
            }
        }
    }
    let mut bytes = Vec::new();
    if multi {
        let parts: Vec<&str> = rings.split('|').collect();
        bytes.push(1);
        bytes.extend(6u32.to_le_bytes());
        bytes.extend((parts.len() as u32).to_le_bytes());
        for part in parts {
            polygon(&mut bytes, part);
        }
    } else {
        polygon(&mut bytes, rings);
    }
    bytes.iter().fold(String::new(), |mut hex, byte| {
        write!(hex, "{byte:02X}").unwrap();
        hex
    })
}

struct Inputs {
    directory: PathBuf,
    /// id and WKT of each probe square.
    probes: Vec<(i64, String)>,
    /// (x, y) of each grid Point, by id.
    grid: Vec<(f64, f64)>,
}

impl Drop for Inputs {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.directory).ok();
    }
}

fn inputs() -> Inputs {
    let directory =
        std::env::temp_dir().join(format!("cugeo-validity-live-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut probes = Vec::new();
    for (file, rows) in [
        ("shapes.csv", fixture("shapes.tsv")),
        ("probes.csv", fixture("probes.tsv")),
    ] {
        let mut text = String::from("id,wkb\n");
        for row in rows {
            let id: i64 = row[0].parse().unwrap();
            let wkb = hex_wkb(row[2].starts_with("MULTIPOLYGON"), &row[3]);
            for _ in 0..copies(id) {
                writeln!(text, "{id},{wkb}").unwrap();
            }
            if file == "probes.csv" {
                probes.push((id, row[2].clone()));
            }
        }
        fs::write(directory.join(file), text).unwrap();
    }
    let mut mixed = String::from("id,wkt\n");
    for row in fixture("points.tsv") {
        if row[0] == "grid" {
            writeln!(mixed, "{},\"POINT({} {})\"", row[1], row[2], row[3]).unwrap();
        }
    }
    writeln!(
        mixed,
        "{MIXED_POLYGON},\"POLYGON((100 100,101 100,101 101,100 101,100 100))\""
    )
    .unwrap();
    fs::write(directory.join("mixed.csv"), mixed).unwrap();
    let mut points: BTreeMap<String, String> = BTreeMap::new();
    let mut grid = Vec::new();
    for row in fixture("points.tsv") {
        let text = points
            .entry(row[0].clone())
            .or_insert_with(|| String::from("id,x,y\n"));
        writeln!(text, "{},{},{}", row[1], row[2], row[3]).unwrap();
        if row[0] == "grid" {
            assert_eq!(
                row[1].parse::<usize>().unwrap(),
                grid.len(),
                "dense grid ids"
            );
            grid.push((row[2].parse().unwrap(), row[3].parse().unwrap()));
        }
    }
    for (set, text) in points {
        fs::write(directory.join(format!("{set}.csv")), text).unwrap();
    }
    Inputs {
        directory,
        probes,
        grid,
    }
}

fn catalog(inputs: &Inputs) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    for (name, geometry) in [
        (
            "shapes",
            CsvGeometry::HexWkb {
                column: "wkb".into(),
            },
        ),
        (
            "probes",
            CsvGeometry::HexWkb {
                column: "wkb".into(),
            },
        ),
        (
            "mixed",
            CsvGeometry::Wkt {
                column: "wkt".into(),
            },
        ),
    ] {
        catalog
            .insert_csv(
                name,
                inputs.directory.join(format!("{name}.csv")),
                CsvSourceOptions::new(geometry, 0),
            )
            .unwrap();
    }
    for name in ["grid", "distance"] {
        catalog
            .insert_csv(
                name,
                inputs.directory.join(format!("{name}.csv")),
                CsvSourceOptions::new(
                    CsvGeometry::PointXy {
                        x: "x".into(),
                        y: "y".into(),
                    },
                    0,
                ),
            )
            .unwrap();
    }
    catalog
}

/// A result cell as text: integers in decimal, float8 by `{:?}` (shortest
/// round trip), NULL as `\N`.
fn rows(result: &GroupedHostResult) -> Vec<Vec<String>> {
    let count = usize::try_from(result.row_count()).unwrap();
    (0..count)
        .map(|row| {
            result
                .columns()
                .iter()
                .map(|column| {
                    if column.validity().is_some_and(|validity| validity[row] == 0) {
                        return "\\N".to_owned();
                    }
                    match column.values() {
                        HostColumnValues::Int32(values) => values[row].to_string(),
                        HostColumnValues::Int64(values) => values[row].to_string(),
                        HostColumnValues::Float64(values) => format!("{:?}", values[row]),
                        other => panic!("unexpected result column {other:?}"),
                    }
                })
                .collect()
        })
        .collect()
}

/// Runs `sql` on every route and chunking, and returns its rows, which must
/// be the same on each.
fn run(
    inputs: &Inputs,
    bootstrap: &NativeQueryBootstrap,
    sql: &str,
    chunk: &str,
) -> Vec<Vec<String>> {
    let mut answer: Option<Vec<Vec<String>>> = None;
    for chunk_rows in [None, Some(chunk)] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let request = LocalFileQueryRequest {
                sql: sql.to_owned(),
                sql_path: inputs.directory.join("query.sql"),
                file_catalog: catalog(inputs),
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
            )
            .unwrap_or_else(|error| panic!("{fusion:?} chunk rows {chunk_rows:?}: {error}\n{sql}"));
            let mut rows = rows(&result);
            rows.sort();
            match &answer {
                None => answer = Some(rows),
                Some(first) => assert_eq!(
                    &rows, first,
                    "{fusion:?} chunk rows {chunk_rows:?} differs from the default route\n{sql}"
                ),
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    answer.unwrap()
}

/// The (first, second) id pairs of `rows`, sorted, duplicates kept.
fn pairs(rows: Vec<Vec<String>>) -> Vec<(i64, i64)> {
    let mut pairs: Vec<(i64, i64)> = rows
        .into_iter()
        .map(|row| (row[0].parse().unwrap(), row[1].parse().unwrap()))
        .collect();
    pairs.sort();
    pairs
}

/// Each of `pairs` `times(pair)` times, sorted.
fn bag(
    pairs: impl IntoIterator<Item = (i64, i64)>,
    times: impl Fn((i64, i64)) -> usize,
) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = pairs
        .into_iter()
        .flat_map(|pair| iter::repeat_n(pair, times(pair)))
        .collect();
    out.sort();
    out
}

/// A (shape, probe) pair as many times as both are loaded.
fn shape_probe(pair: (i64, i64)) -> usize {
    copies(pair.0) * copies(pair.1)
}

/// The fixture's `true` (shape, probe) pairs of `predicate`, with the known
/// differences of the relate construction toggled.
fn expected_pairs(predicate: &str) -> BTreeSet<(i64, i64)> {
    let known: BTreeSet<(String, i64, i64)> =
        table(&sdk_tests().join("sdk/validity_known_differences.tsv"))
            .into_iter()
            .map(|row| {
                (
                    row[0].clone(),
                    row[1].parse().unwrap(),
                    row[2].parse().unwrap(),
                )
            })
            .collect();
    fixture("pairs.tsv")
        .into_iter()
        .filter(|row| row[0] == predicate)
        .filter_map(|row| {
            let (shape, probe): (i64, i64) = (row[1].parse().unwrap(), row[2].parse().unwrap());
            let listed = known.contains(&(predicate.to_owned(), shape, probe));
            ((row[3] == "t") != listed).then_some((shape, probe))
        })
        .collect()
}

const GEOMETRY: &str = "ST_GeomFromWKB";

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn invalid_polygon_answers_match_postgis() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let inputs = inputs();

    for (name, function) in [
        ("intersects", "ST_Intersects"),
        ("contains", "ST_Contains"),
        ("within", "ST_Within"),
        ("covers", "ST_Covers"),
        ("coveredby", "ST_CoveredBy"),
        ("touches", "ST_Touches"),
    ] {
        for reverse in [false, true] {
            let (a, b) = if reverse { ("p", "s") } else { ("s", "p") };
            let sql = format!(
                "SELECT s.id AS shape, p.id AS probe FROM shapes s JOIN probes p \
                 ON {function}({GEOMETRY}({a}.geometry), {GEOMETRY}({b}.geometry))"
            );
            let predicate = if reverse {
                format!("{name}_rev")
            } else {
                name.to_owned()
            };
            assert_eq!(
                pairs(run(&inputs, &bootstrap, &sql, "5")),
                bag(expected_pairs(&predicate), shape_probe),
                "{predicate}"
            );
        }
    }

    let intersects = expected_pairs("intersects");
    for (probe, wkt) in &inputs.probes {
        let sql = format!(
            "SELECT s.id AS shape, {probe} AS probe FROM shapes s \
             WHERE ST_Intersects({GEOMETRY}(s.geometry), ST_GeomFromText('{wkt}'))"
        );
        let expected = bag(
            intersects.iter().filter(|pair| pair.1 == *probe).copied(),
            |pair| copies(pair.0),
        );
        assert_eq!(
            pairs(run(&inputs, &bootstrap, &sql, "5")),
            expected,
            "literal probe {probe}"
        );
    }

    // Per shape, each grid Point's location (`I`, `B`, `E`) and ST_Touches
    // answer (`t`, `f`; `T`, `F` where the reference's answer depends on its cache).
    let grid: BTreeMap<i64, (Vec<u8>, Vec<u8>)> = fixture("grid.tsv")
        .into_iter()
        .map(|row| {
            (
                row[0].parse().unwrap(),
                (row[1].clone().into_bytes(), row[2].clone().into_bytes()),
            )
        })
        .collect();
    for table in ["grid", "mixed"] {
        for (function, point_first) in [
            ("ST_Intersects", true),
            ("ST_Intersects", false),
            ("ST_Within", true),
            ("ST_Within", false),
            ("ST_CoveredBy", true),
            ("ST_Contains", false),
            ("ST_Contains", true),
            ("ST_Covers", false),
            ("ST_Touches", true),
            ("ST_Touches", false),
        ] {
            let (a, b) = if point_first { ("g", "s") } else { ("s", "g") };
            let sql = format!(
                "SELECT s.id AS shape, g.id AS point FROM {table} g JOIN shapes s \
                 ON {function}({GEOMETRY}({a}.geometry), {GEOMETRY}({b}.geometry))"
            );
            let holds = |location: u8, touches: u8| match function {
                "ST_Intersects" => location != b'E',
                "ST_Within" => point_first && location == b'I',
                "ST_CoveredBy" => point_first && location != b'E',
                "ST_Contains" => !point_first && location == b'I',
                "ST_Covers" => !point_first && location != b'E',
                _ => touches == b't' || touches == b'T',
            };
            let expected = bag(
                grid.iter().flat_map(|(shape, (locations, touches))| {
                    locations
                        .iter()
                        .zip(touches)
                        .enumerate()
                        .filter(|(_, (location, touch))| holds(**location, **touch))
                        .map(move |(point, _)| (*shape, point as i64))
                }),
                |pair| copies(pair.0),
            );
            assert!(expected.len() < grid.len() * inputs.grid.len());
            assert_eq!(
                pairs(run(&inputs, &bootstrap, &sql, "700")),
                expected,
                "{function} on the {table} Points, the Point first: {point_first}"
            );
        }
    }

    // A Read relation decodes one column for at most 8 functions, so the
    // measures and the envelope's run as two queries.
    let measures = run(
        &inputs,
        &bootstrap,
        &format!(
            "SELECT s.id, ST_Area({GEOMETRY}(s.geometry)), ST_NPoints({GEOMETRY}(s.geometry)), \
             ST_XMin({GEOMETRY}(s.geometry)), ST_YMin({GEOMETRY}(s.geometry)), \
             ST_XMax({GEOMETRY}(s.geometry)), ST_YMax({GEOMETRY}(s.geometry)) FROM shapes s"
        ),
        "5",
    );
    let envelopes = run(
        &inputs,
        &bootstrap,
        &format!(
            "SELECT s.id, ST_XMin(ST_Envelope({GEOMETRY}(s.geometry))), \
             ST_YMin(ST_Envelope({GEOMETRY}(s.geometry))), \
             ST_XMax(ST_Envelope({GEOMETRY}(s.geometry))), \
             ST_YMax(ST_Envelope({GEOMETRY}(s.geometry))), \
             ST_NPoints(ST_Envelope({GEOMETRY}(s.geometry))) FROM shapes s"
        ),
        "5",
    );
    let (mut expected_measures, mut expected_envelopes) = (Vec::new(), Vec::new());
    for row in fixture("unary.tsv") {
        let number = |text: &str| {
            if text.is_empty() {
                "\\N".to_owned()
            } else {
                format!("{:?}", text.parse::<f64>().unwrap())
            }
        };
        let envelope: Vec<f64> = row[7]
            .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
            .filter(|token| !token.is_empty())
            .map(|token| token.parse().unwrap())
            .collect();
        let mut measure = vec![row[0].clone(), number(&row[1]), row[2].clone()];
        measure.extend(row[3..7].iter().map(|value| number(value)));
        let times = copies(row[0].parse().unwrap());
        expected_measures.extend(iter::repeat_n(measure, times));
        let mut bounds = vec![row[0].clone()];
        bounds.extend(row[3..7].iter().map(|value| number(value)));
        bounds.push((envelope.len() / 2).to_string());
        expected_envelopes.extend(iter::repeat_n(bounds, times));
    }
    expected_measures.sort();
    expected_envelopes.sort();
    assert_eq!(
        measures, expected_measures,
        "ST_Area, ST_NPoints and the bounds"
    );
    assert_eq!(envelopes, expected_envelopes, "ST_Envelope");

    let distances = run(
        &inputs,
        &bootstrap,
        &format!(
            "SELECT s.id, d.id, ST_Distance({GEOMETRY}(d.geometry), {GEOMETRY}(s.geometry)) \
             FROM distance d JOIN shapes s ON ST_DWithin({GEOMETRY}(d.geometry), {GEOMETRY}(s.geometry), 1000)"
        ),
        "5",
    );
    // An EMPTY shape's distance is NULL, and the join's ST_DWithin drops it.
    let expected: Vec<Vec<String>> = fixture("distance.tsv")
        .into_iter()
        .filter(|row| !row[2].is_empty())
        .flat_map(|row| {
            let times = copies(row[0].parse().unwrap());
            iter::repeat_n(
                vec![
                    row[0].clone(),
                    row[1].clone(),
                    format!("{:?}", row[2].parse::<f64>().unwrap()),
                ],
                times,
            )
        })
        .collect();
    let band = Band {
        distances: vec![2],
        averages: Vec::new(),
        scale: distance_scale(),
        order: Vec::new(),
    };
    let cells = |rows: Vec<Vec<String>>| {
        let mut rows: Vec<_> = rows
            .iter()
            .map(|row| canonical(&row.join("\t"), "iif"))
            .collect();
        rows.sort();
        rows
    };
    let (distances, expected) = (cells(distances), cells(expected));
    assert!(
        band.rows_match(&distances, &expected, "iif"),
        "ST_Distance: {distances:?} against {expected:?}"
    );
}
