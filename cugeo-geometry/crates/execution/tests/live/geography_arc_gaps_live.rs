// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{CsvGeometry, CsvSourceOptions, FileRelation, LocalFileCatalog},
};
use std::{fmt::Write as _, fs};

const MERIDIAN: &str =
    include_str!("../../../../backends/cuda/tests/geometry/fixtures/spheroid-arcs/meridian.tsv");

/// A binary64 written by Python's `float.hex()`: `0x1.<13 hex>p<e>` or `0x0.<13 hex>p-1022`.
fn hex_float(text: &str) -> f64 {
    let (mantissa, exponent) = text.strip_prefix("0x").unwrap().split_once('p').unwrap();
    let (lead, fraction) = mantissa.split_once('.').unwrap();
    assert_eq!(fraction.len(), 13, "{text}");
    let fraction = u64::from_str_radix(fraction, 16).unwrap();
    let exponent: i64 = exponent.parse().unwrap();
    let bits = match lead {
        "0" => {
            assert_eq!(exponent, -1022, "{text}");
            fraction
        }
        "1" => {
            assert!((-1022..=1023).contains(&exponent), "{text}");
            (((exponent + 1023) as u64) << 52) | fraction
        }
        _ => panic!("{text}"),
    };
    f64::from_bits(bits)
}

/// The hex EWKB of an SRID 4326 LineString through `ordinates` (x, y pairs).
fn linestring(ordinates: &[f64]) -> String {
    let mut bytes = vec![1u8];
    for word in [0x2000_0002u32, 4326, (ordinates.len() / 2) as u32] {
        bytes.extend(word.to_le_bytes());
    }
    for ordinate in ordinates {
        bytes.extend(ordinate.to_le_bytes());
    }
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

/// A session over relation `geos(id, group_id, g)`, the WGS84 geography of `rows`
/// (id, group, hex EWKB).
fn geography_session(
    fusion: Fusion,
    tag: &str,
    rows: &[(String, String, String)],
) -> (QuerySession, LocalFileCatalog) {
    let mut csv = String::from("id,group_id,location\n");
    for (id, group, ewkb) in rows {
        writeln!(csv, "{id},{group},{ewkb}").unwrap();
    }
    let directory = std::env::temp_dir().join(format!(
        "geography-arc-gaps-{tag}-{}-{fusion:?}",
        std::process::id()
    ));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("rows.csv");
    fs::write(&path, csv).unwrap();
    let mut raw = LocalFileCatalog::new();
    raw.insert_csv(
        "arcs",
        path.clone(),
        CsvSourceOptions::new(
            CsvGeometry::HexWkb {
                column: "location".into(),
            },
            4326,
        ),
    )
    .unwrap();
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap()
    .with_select_options(SelectOptions {
        fusion,
        ..Default::default()
    });
    let result = session
        .execute(
            "SELECT id,group_id,geometry::geography AS g FROM arcs",
            &raw,
            ResultGeometryEncoding::Auto,
        )
        .unwrap_or_else(|error| panic!("{fusion:?} geography construction: {error:?}"));
    let registered = session.register_result(&result, &[]).unwrap();
    let mut typed = LocalFileCatalog::new();
    typed
        .insert_registered(FileRelation::new("geos").unwrap(), registered)
        .unwrap();
    fs::remove_file(path).unwrap();
    fs::remove_dir(directory).unwrap();
    (session, typed)
}

/// Distance and DWithin at 0, `below`, `above` and 1 m between the two members of
/// `group`, in both operand orders: one `(lhs, rhs, values)` line per order.
fn metrics(
    session: &mut QuerySession,
    typed: &LocalFileCatalog,
    group: &str,
    spheroid: bool,
    below: f64,
    above: f64,
) -> Vec<Vec<String>> {
    let mut result = session
        .execute(
            &format!(
                "SELECT a.id AS lhs,b.id AS rhs,ST_Distance(a.g,b.g,{spheroid}) AS meters,
                 ST_DWithin(a.g,b.g,0,{spheroid}) AS zero,
                 ST_DWithin(a.g,b.g,CAST({below:.17e} AS DOUBLE PRECISION),{spheroid}) AS below,
                 ST_DWithin(a.g,b.g,CAST({above:.17e} AS DOUBLE PRECISION),{spheroid}) AS above,
                 ST_DWithin(a.g,b.g,1,{spheroid}) AS coarse
                 FROM geos a INNER JOIN geos b ON a.group_id=b.group_id
                 WHERE a.group_id='{group}' AND a.id<>b.id ORDER BY lhs,rhs"
            ),
            typed,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap_or_else(|error| panic!("{group} spheroid={spheroid}: {error:?}"));
    let mut output = Vec::new();
    write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("lhs\trhs\tmeters\tzero\tbelow\tabove\tcoarse")
    );
    lines
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect()
}

fn check_meridian_gaps(fusion: Fusion) {
    let rows: Vec<Vec<&str>> = MERIDIAN
        .lines()
        .map(|line| line.split_ascii_whitespace().collect())
        .collect();
    let mut arcs = Vec::new();
    for row in &rows {
        assert_eq!(row.len(), 12);
        let ordinates: Vec<f64> = row[1..9].iter().map(|x| x.parse().unwrap()).collect();
        let left = (
            format!("{}-left", row[0]),
            row[0].to_owned(),
            linestring(&ordinates[..4]),
        );
        if !arcs.contains(&left) {
            arcs.push(left);
            arcs.push((
                format!("{}-right", row[0]),
                row[0].to_owned(),
                linestring(&ordinates[4..]),
            ));
        }
    }
    assert_eq!(arcs.len(), rows.len());
    let (mut session, typed) = geography_session(fusion, "meridian", &arcs);
    for row in &rows {
        let (name, spheroid) = (row[0], row[9] == "0");
        assert!(matches!(row[9], "0" | "1"));
        let (below, above) = (hex_float(row[10]), hex_float(row[11]));
        assert!(below > 0. && below.to_bits() + 1 == above.to_bits() && above < 1.);
        let lines = metrics(&mut session, &typed, name, spheroid, below, above);
        let orders = [
            (format!("{name}-left"), format!("{name}-right")),
            (format!("{name}-right"), format!("{name}-left")),
        ];
        assert_eq!(lines.len(), orders.len(), "{name} spheroid={spheroid}");
        // The published Distance is the midpoint of an outward-rounded enclosure of a
        // minimum in (below, above]; four bound widths admit that rounding.
        let slack = 4. * (above - below);
        for (values, (left, right)) in lines.iter().zip(&orders) {
            let label = format!("{fusion:?} {name} spheroid={spheroid} {left}->{right}");
            assert_eq!((&values[0], &values[1]), (left, right), "{label}");
            let meters: f64 = values[2].parse().unwrap();
            assert!(
                meters > 0. && meters >= below - slack && meters <= above + slack,
                "{label}: {meters:e} outside [{below:e}, {above:e}]"
            );
            assert_eq!(&values[3..], &["false", "false", "true", "true"], "{label}");
        }
    }
    eprintln!(
        "{fusion:?}: {} certified meridian rows, Distance and 4 radii in both orders",
        rows.len()
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_meridian_gaps_match_certified_bounds() {
    check_meridian_gaps(Fusion::Enabled);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_meridian_gaps_match_certified_bounds_unfused() {
    check_meridian_gaps(Fusion::Disabled);
}

fn check_subnormal_crossings(fusion: Fusion) {
    let h = f64::from_bits(1);
    // Both arcs of each pair contain (0,0), so the minimum is exactly zero.
    let pairs = [
        ("cross", [-10., -h, 10., h], [-10., h, 10., -h]),
        ("equator-cross", [0., -h, 0., 10.], [-10., 0., 10., 0.]),
    ];
    let reversed = |arc: &[f64; 4]| [arc[2], arc[3], arc[0], arc[1]];
    let mut arcs = Vec::new();
    let mut groups = Vec::new();
    for (name, left, right) in &pairs {
        for (left_direction, left) in [("forward", *left), ("reversed", reversed(left))] {
            for (right_direction, right) in [("forward", *right), ("reversed", reversed(right))] {
                let group = format!("{name}-{left_direction}-{right_direction}");
                arcs.push((format!("{group}-left"), group.clone(), linestring(&left)));
                arcs.push((format!("{group}-right"), group.clone(), linestring(&right)));
                groups.push(group);
            }
        }
    }
    let (mut session, typed) = geography_session(fusion, "crossing", &arcs);
    for group in &groups {
        for spheroid in [true, false] {
            let lines = metrics(&mut session, &typed, group, spheroid, 1., 1.);
            let orders = [
                (format!("{group}-left"), format!("{group}-right")),
                (format!("{group}-right"), format!("{group}-left")),
            ];
            assert_eq!(lines.len(), orders.len(), "{group} spheroid={spheroid}");
            for (values, (left, right)) in lines.iter().zip(&orders) {
                let label = format!("{fusion:?} {group} spheroid={spheroid} {left}->{right}");
                assert_eq!((&values[0], &values[1]), (left, right), "{label}");
                assert_eq!(
                    &values[2..],
                    &["0", "true", "true", "true", "true"],
                    "{label}"
                );
            }
        }
    }
    eprintln!(
        "{fusion:?}: {} crossing groups, both metrics and orders",
        groups.len()
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_subnormal_crossings_measure_zero() {
    check_subnormal_crossings(Fusion::Enabled);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_subnormal_crossings_measure_zero_unfused() {
    check_subnormal_crossings(Fusion::Disabled);
}
