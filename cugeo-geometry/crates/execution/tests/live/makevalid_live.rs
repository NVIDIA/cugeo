// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_MakeValid through the public local-file path on the GPU, against
//! the pinned reference's rows (`tests/fixtures/reference-environment.json`).
//!
//! Integer and text cells compare exactly. Geometry cells compare under
//! `backends/cuda/contracts/makevalid.md`: types, axes, nesting,
//! vertex counts, coordinate bits and ring direction exactly; each closed
//! ring up to its start vertex; holes, and the members of a Multi type or
//! collection, as bags within their parent. A computed geometry (kind `c`:
//! a centroid or an overlay of repairs) compares the same way with each
//! finite coordinate rounded to a multiple of [`QUANTUM`], and a float cell
//! (kind `f`) within a relative 1e-9.

use cugeo_geometry_execution::{
    file_query::RejectionLayer,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

use crate::failure_codes::codes;
use crate::postgres_errors::ErrorCase;

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
/// The coordinate grid of a computed geometry: 2^-30, far above the few
/// ulps a centroid's sums or an overlay's crossings differ from the reference engine's by
/// (`backends/cuda/contracts/geometry-overlay.md`, "Numerics").
const QUANTUM: f64 = 1.0 / (1u64 << 30) as f64;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/makevalid")
}

struct Fixture {
    tables: Vec<String>,
    cases: Vec<(String, Vec<u8>, bool)>,
    errors: Vec<(String, ErrorCase)>,
    refusals: Vec<(String, Option<String>, String)>,
}

fn fixture() -> Fixture {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    for (name, hash) in manifest["sha256"].as_object().unwrap() {
        let data = fs::read(root().join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(data)),
            hash.as_str().unwrap(),
            "{name}"
        );
    }
    let list = |key: &str| manifest[key].as_array().unwrap().clone();
    let name = |entry: &serde_json::Value| entry["name"].as_str().unwrap().to_owned();
    let fixture = Fixture {
        tables: list("tables")
            .iter()
            .map(|table| table.as_str().unwrap().to_owned())
            .collect(),
        cases: list("cases")
            .iter()
            .map(|case| {
                (
                    name(case),
                    case["kinds"].as_str().unwrap().bytes().collect(),
                    case["ordered"].as_bool().unwrap(),
                )
            })
            .collect(),
        errors: list("errors")
            .iter()
            .map(|case| (name(case), ErrorCase::parse(case)))
            .collect(),
        refusals: list("refusals")
            .iter()
            .map(|case| {
                (
                    name(case),
                    case["native_status"].as_str().map(str::to_owned),
                    case["refusal_class"].as_str().unwrap().to_owned(),
                )
            })
            .collect(),
    };
    let listed: std::collections::BTreeSet<_> = (fixture.cases.iter().map(|c| &c.0))
        .chain(fixture.errors.iter().map(|c| &c.0))
        .chain(fixture.refusals.iter().map(|c| &c.0))
        .map(|name| format!("{name}.sql"))
        .collect();
    let present = fs::read_dir(root())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".sql"))
        .collect();
    assert_eq!(listed, present, "every SQL case must be examined");
    assert!(
        !fixture.cases.is_empty() && !fixture.errors.is_empty() && !fixture.refusals.is_empty(),
        "the manifest lists no cases of a kind"
    );
    fixture
}

fn execute(
    fixture: &Fixture,
    name: &str,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<cugeo_geometry_execution::grouped_request::GroupedHostResult, LocalFileQueryError> {
    let sql_path = root().join(format!("{name}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for table in &fixture.tables {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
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

/// A geometry with exact coordinate bits, its order-free parts sorted.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Shape {
    Point(Vec<u64>),
    Line(Vec<Vec<u64>>),
    Polygon(Vec<Vec<Vec<u64>>>),
    Collection(u32, Vec<Shape>),
}

/// A record's family, axis count and SRID.
type Header = (u32, usize, Option<u32>);

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    little: bool,
    quantum: Option<f64>,
}

impl Reader<'_> {
    fn u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.bytes.get(self.at..self.at + 4)?.try_into().ok()?;
        self.at += 4;
        Some(if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.bytes.get(self.at..self.at + 8)?.try_into().ok()?;
        self.at += 8;
        Some(if self.little {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        })
    }

    /// A coordinate's bits, or with a quantum those of the nearest grid
    /// value (zero unsigned) when it is finite.
    fn coordinate(&mut self) -> Option<u64> {
        let bits = self.u64()?;
        let value = f64::from_bits(bits);
        Some(match self.quantum {
            Some(quantum) if value.is_finite() => {
                ((value / quantum).round() * quantum + 0.0).to_bits()
            }
            _ => bits,
        })
    }

    fn points(&mut self, axes: usize) -> Option<Vec<Vec<u64>>> {
        let count = self.u32()?;
        (0..count)
            .map(|_| (0..axes).map(|_| self.coordinate()).collect())
            .collect()
    }

    /// The (family, axes, SRID) and normalized shape of the next ISO WKB or
    /// EWKB record.
    fn shape(&mut self) -> Option<(Header, Shape)> {
        self.little = *self.bytes.get(self.at)? == 1;
        self.at += 1;
        let word = self.u32()?;
        let srid = (word & 0x2000_0000 != 0).then(|| self.u32()).flatten();
        let ewkb_axes = usize::from(word & 0x8000_0000 != 0) + usize::from(word & 0x4000_0000 != 0);
        let iso = word & 0x0fff_ffff;
        let (family, axes) = (
            iso % 1000,
            2 + ewkb_axes + [0, 1, 1, 2][(iso / 1000) as usize % 4],
        );
        let shape = match family {
            1 => Shape::Point(self.points_of_point(axes)?),
            2 => Shape::Line(self.points(axes)?),
            3 => {
                let rings = self.u32()?;
                let mut out: Vec<Vec<Vec<u64>>> = (0..rings)
                    .map(|_| self.points(axes).map(closed_ring))
                    .collect::<Option<_>>()?;
                if out.len() > 1 {
                    out[1..].sort();
                }
                Shape::Polygon(out)
            }
            4..=7 => {
                let count = self.u32()?;
                let mut members = (0..count)
                    .map(|_| {
                        let ((member, member_axes, _), shape) = self.shape()?;
                        (member_axes == axes && (family == 7 || member == family - 3))
                            .then_some(shape)
                    })
                    .collect::<Option<Vec<_>>>()?;
                members.sort();
                Shape::Collection(family, members)
            }
            _ => return None,
        };
        Some(((family, axes, srid), shape))
    }

    fn points_of_point(&mut self, axes: usize) -> Option<Vec<u64>> {
        (0..axes).map(|_| self.coordinate()).collect()
    }
}

/// An open ring rotated to start at its least vertex, direction and
/// repeated vertices kept; a ring that is not closed is left as stored.
fn closed_ring(mut ring: Vec<Vec<u64>>) -> Vec<Vec<u64>> {
    if ring.len() < 2 || ring.first() != ring.last() {
        return ring;
    }
    ring.pop();
    let least = (0..ring.len())
        .min_by(|&i, &j| {
            let key = |p: &Vec<u64>| p.iter().map(|b| f64::from_bits(*b)).collect::<Vec<_>>();
            key(&ring[i])
                .iter()
                .zip(key(&ring[j]).iter())
                .map(|(a, b)| a.total_cmp(b))
                .find(|o| o.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    ring.rotate_left(least);
    let first = ring.first().cloned();
    ring.extend(first);
    ring
}

fn normalized(hex: &str, quantum: Option<f64>) -> Option<(Header, Shape)> {
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    let mut reader = Reader {
        bytes: &bytes,
        at: 0,
        little: true,
        quantum,
    };
    let shape = reader.shape()?;
    (reader.at == bytes.len()).then_some(shape)
}

fn same_cell(actual: &str, expected: &str, kind: u8) -> bool {
    let shapes = |quantum| matches!((normalized(actual, quantum), normalized(expected, quantum)), (Some(a), Some(e)) if a == e);
    actual == expected
        || match kind {
            b'g' => shapes(None),
            b'c' => shapes(Some(QUANTUM)),
            b'f' => matches!(
                (actual.parse::<f64>(), expected.parse::<f64>()),
                (Ok(a), Ok(e)) if (a - e).abs() <= 1e-9 * e.abs().max(1.0)
            ),
            _ => false,
        }
}

/// Rows in order (ordered cases), else matched as a multiset.
fn compare(label: &str, kinds: &[u8], ordered: bool, actual: &str, expected: &str) {
    let actual: Vec<&str> = actual.lines().collect();
    let expected: Vec<&str> = expected.lines().collect();
    assert_eq!(actual.len(), expected.len(), "{label}: {actual:#?}");
    let row_matches = |a: &str, e: &str| {
        let (cells, wanted): (Vec<&str>, Vec<&str>) =
            (a.split('\t').collect(), e.split('\t').collect());
        cells.len() == kinds.len()
            && wanted.len() == kinds.len()
            && cells
                .iter()
                .zip(&wanted)
                .zip(kinds)
                .all(|((a, e), kind)| same_cell(a, e, *kind))
    };
    if ordered {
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
        let Some(i) = (0..actual.len()).find(|&i| !used[i] && row_matches(actual[i], e)) else {
            panic!("{label}: no row matches\n  want {e}\n  got  {actual:#?}");
        };
        used[i] = true;
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn makevalid_matches_postgresql() {
    let fixture = fixture();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for chunk_rows in [None, Some("5"), Some("1")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let label = |name: &str| format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
            for (name, kinds, ordered) in &fixture.cases {
                let label = label(name);
                let result = execute(&fixture, name, &bootstrap, fusion)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let mut tsv = Vec::new();
                write_tsv(&result, &mut tsv).unwrap();
                let tsv = String::from_utf8(tsv).unwrap();
                let body = tsv.split_once('\n').map_or("", |(_, body)| body);
                let expected = fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
                compare(&label, kinds, *ordered, body, &expected);
            }
            for (name, error) in &fixture.errors {
                let label = label(name);
                error.check(
                    &label,
                    &execute(&fixture, name, &bootstrap, fusion).expect_err(&label),
                );
            }
            for (name, native_status, refusal_class) in &fixture.refusals {
                let label = label(name);
                let error = execute(&fixture, name, &bootstrap, fusion).expect_err(&label);
                let codes = codes(&error).unwrap_or_else(|| panic!("{label}: {error}"));
                assert_eq!(
                    (
                        codes.native_status,
                        codes.layer == RejectionLayer::Native,
                        codes.refusal_class.map(|class| class.as_str()),
                    ),
                    (
                        native_status.as_deref(),
                        native_status.is_some(),
                        Some(refusal_class.as_str()),
                    ),
                    "{label}: {error}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    bootstrap.trim_io_pinned_cache(0).unwrap();
}
