// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The grouped ST_Union(geometry) aggregate under a 1 GiB device-memory cap
//! (the least the local-file path takes), run by `cugeo-geometry-query` over hex-WKB
//! CSVs generated here, where the union of every group at once does not fit
//! the cap but each group's does:
//! - a million overlapping, jittered quadrilaterals and two-part
//!   MultiPolygons with NULL and EMPTY rows in 1000 groups (about 100 MiB of
//!   WKB, about 2 GiB of device memory to union uncapped), which the capped
//!   state spills by group-key range and finishes in more than one range;
//! - 32 groups of 300 horizontal and 300 vertical unit-wide strips that
//!   cross in a grid (little WKB, 90000 crossings per group), whose finish
//!   runs out of device memory and is narrowed until it fits.
//!
//! The profile's `aggregate` event shows the spill, the ranges and the
//! narrowing. The tiles' oracle is the same query uncapped, row for row,
//! each cell compared as `region_overlay_live.rs` compares PostgreSQL's
//! (`support/overlay_cells.rs`): a spilled range returns its members in
//! another order, which the union's ring starts, part order, collinear
//! vertices and area sum may follow. A grid's union area is 2 n L - n^2 for n strips of length L each
//! way, exact in binary64 at these integer coordinates. The per-group
//! answers against PostgreSQL are the `region-overlay` fixtures'.

use serde_json::Value;
use std::{fmt::Write as _, fs, path::Path, process::Command};

use crate::overlay_cells::same_cell;

const ROWS: u64 = 1_000_000;
const GROUP_ROWS: u64 = 1_000;
const GRID_GROUPS: u64 = 32;
const STRIPS: u64 = 300;
const STRIP_LENGTH: f64 = 600.0;

/// A uniform value in [-0.5, 0.5) from `seed` (splitmix64).
fn jitter(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

/// Little-endian WKB of a Polygon of one closed quadrilateral ring of side
/// `s` at (x, y), each corner moved by up to 0.15 s.
fn quad(out: &mut Vec<u8>, id: u64, x: f64, y: f64, s: f64) {
    let corners = [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)];
    let ring: Vec<(f64, f64)> = (0_u64..)
        .zip(corners)
        .map(|(corner, (dx, dy))| {
            let at = 8 * id + 2 * corner;
            (
                x + dx + 0.3 * s * jitter(at),
                y + dy + 0.3 * s * jitter(at + 1),
            )
        })
        .collect();
    out.extend_from_slice(&[1, 3, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0]);
    for (px, py) in ring.iter().chain(std::iter::once(&ring[0])) {
        out.extend_from_slice(&px.to_le_bytes());
        out.extend_from_slice(&py.to_le_bytes());
    }
}

/// Row `id`'s WKB: NULL every 97th row, an EMPTY Polygon every 89th, a
/// MultiPolygon of a tile and a small part inside it every 13th, else a
/// tile of side 1.1 on the unit grid (so neighbours overlap).
fn member(id: u64) -> Option<Vec<u8>> {
    let side = (ROWS as f64).sqrt() as u64 + 1;
    let (x, y) = ((id % side) as f64, (id / side) as f64);
    let mut wkb = Vec::new();
    if id % 97 == 0 {
        return None;
    } else if id % 89 == 0 {
        wkb.extend_from_slice(&[1, 3, 0, 0, 0, 0, 0, 0, 0]);
    } else if id % 13 == 0 {
        wkb.extend_from_slice(&[1, 6, 0, 0, 0, 2, 0, 0, 0]);
        quad(&mut wkb, id, x, y, 1.1);
        quad(&mut wkb, id + ROWS, x + 0.5, y + 0.5, 0.3);
    } else {
        quad(&mut wkb, id, x, y, 1.1);
    }
    Some(wkb)
}

/// Little-endian WKB of the rectangle [x0, x1] x [y0, y1].
fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<u8> {
    let mut wkb = vec![1, 3, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0];
    for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)] {
        wkb.extend_from_slice(&x.to_le_bytes());
        wkb.extend_from_slice(&y.to_le_bytes());
    }
    wkb
}

/// Group `g`'s grid: strip i of each direction at 2i, both STRIP_LENGTH
/// long, apart from every other group's.
fn grid() -> impl Iterator<Item = (u64, Option<Vec<u8>>)> {
    (0..GRID_GROUPS).flat_map(|g| {
        let x = g as f64 * 2.0 * STRIP_LENGTH;
        (0..STRIPS).flat_map(move |i| {
            let at = 2.0 * i as f64;
            [
                (g, Some(rectangle(x, at, x + STRIP_LENGTH, at + 1.0))),
                (g, Some(rectangle(x + at, 0.0, x + at + 1.0, STRIP_LENGTH))),
            ]
        })
    })
}

fn write_csv(path: &Path, rows: impl Iterator<Item = (u64, Option<Vec<u8>>)>) {
    let mut text = String::from("k,wkb\n");
    for (key, wkb) in rows {
        write!(text, "{key},").unwrap();
        for byte in wkb.into_iter().flatten() {
            write!(text, "{byte:02X}").unwrap();
        }
        text.push('\n');
    }
    fs::write(path, text).unwrap();
}

/// `cugeo-geometry-query`'s TSV rows (after the header) for `sql` over `path` as `t`,
/// under `--device-memory-limit` `cap` when given, and the first `aggregate`
/// profile event (the ST_Union's: the plan's first AGGREGATE).
fn run(path: &Path, sql: &str, cap: Option<&str>) -> (Vec<String>, Value) {
    let query = path.with_file_name("query.sql");
    fs::write(&query, sql).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
    command
        .arg("--sql")
        .arg(&query)
        .arg("--csv")
        .arg(format!("t={}", path.display()))
        .arg("hexwkb:wkb")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
    if let Some(cap) = cap {
        command.arg("--device-memory-limit").arg(cap);
    }
    let output = command.output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "the union must execute (cap {cap:?}): {stderr}"
    );
    let aggregate = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["stage"] == "aggregate")
        .unwrap_or_else(|| panic!("no aggregate profile event (cap {cap:?}): {stderr}"));
    let rows = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect();
    (rows, aggregate)
}

fn counter(event: &Value, name: &str) -> u64 {
    event[name]
        .as_u64()
        .unwrap_or_else(|| panic!("aggregate event without {name}: {event}"))
}

fn directory(tag: &str) -> std::path::PathBuf {
    let directory =
        std::env::temp_dir().join(format!("sx-union-device-cap-{tag}-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    directory
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn grouped_union_under_a_device_cap_matches_the_uncapped_run() {
    let directory = directory("tiles");
    let path = directory.join("tiles.csv");
    write_csv(&path, (0..ROWS).map(|id| (id / GROUP_ROWS, member(id))));
    let sql = "SELECT k, ST_Union(ST_GeomFromWKB(geometry)) AS u, \
               ST_Area(ST_Union(ST_GeomFromWKB(geometry))) AS a FROM t GROUP BY k ORDER BY k";
    let (uncapped, _) = run(&path, sql, None);
    let (capped, aggregate) = run(&path, sql, Some("1G"));
    fs::remove_dir_all(&directory).unwrap();
    assert!(
        counter(&aggregate, "spilled_bytes") > 0 && counter(&aggregate, "finish_ranges") > 1,
        "the capped state spills and finishes in more than one range: {aggregate}"
    );
    assert_eq!(
        uncapped.len(),
        (ROWS / GROUP_ROWS) as usize,
        "one row per group"
    );
    assert_eq!(capped.len(), uncapped.len(), "the capped run's rows");
    for (row, (a, e)) in capped.iter().zip(&uncapped).enumerate() {
        let cells = a.split('\t').zip(e.split('\t')).zip([b'k', b'u', b'a']);
        assert!(
            a.split('\t').count() == 3 && cells.clone().all(|((a, e), kind)| same_cell(a, e, kind)),
            "capped row {row} differs from the uncapped one"
        );
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn crossing_grids_under_a_device_cap_narrow_the_finish() {
    let directory = directory("grid");
    let path = directory.join("grid.csv");
    write_csv(&path, grid());
    let sql = "SELECT k, ST_Area(ST_Union(ST_GeomFromWKB(geometry))) AS a \
               FROM t GROUP BY k ORDER BY k";
    let (uncapped, _) = run(&path, sql, None);
    let (capped, aggregate) = run(&path, sql, Some("1G"));
    fs::remove_dir_all(&directory).unwrap();
    assert!(
        counter(&aggregate, "finish_narrowings") > 0 && counter(&aggregate, "finish_ranges") > 1,
        "the capped finish narrows and runs in more than one range: {aggregate}"
    );
    let strips = STRIPS as f64;
    let area = 2.0 * strips * STRIP_LENGTH - strips * strips;
    let expected: Vec<String> = (0..GRID_GROUPS).map(|g| format!("{g}\t{area}")).collect();
    for (label, rows) in [("uncapped", &uncapped), ("capped", &capped)] {
        assert_eq!(rows.len(), expected.len(), "{label} rows");
        for (a, e) in rows.iter().zip(&expected) {
            let cells = a.split('\t').zip(e.split('\t')).zip([b'k', b'a']);
            assert!(
                a.split('\t').count() == 2
                    && cells.clone().all(|((a, e), kind)| same_cell(a, e, kind)),
                "{label} row {a} is not {e}"
            );
        }
    }
}
