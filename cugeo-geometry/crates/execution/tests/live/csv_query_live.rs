// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! CSV files are query sources under a declared geometry mapping: lon/lat
//! columns, a WKT column or a hex-WKB column become the Binary `geometry`
//! column that SQL reads with `ST_GeomFromWKB(geometry)` at SRID 0 or labels
//! with `ST_GeomFromWKB(geometry, literal_srid)`, or source-owned Geometry at
//! a nonzero declared SRID. The oracle is
//! computed here from the generated rows (17-digit ordinates, parsed by
//! `str::parse::<f64>`, which is correctly rounded).

use crate::failure_codes;

use cugeo_geometry_execution::{
    data::HostColumnValues,
    failure::RefusalClass,
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use failure_codes::{codes, Codes};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::PathBuf};

/// One generated point row: id, name and XY (None for NULL ordinates).
type PointRow = (i64, String, Option<(f64, f64)>);

struct Fixture {
    directory: PathBuf,
    points: Vec<PointRow>,
    zones: Vec<(i64, [f64; 4])>,
}

/// A deterministic generator (SplitMix64) so the fixture needs no crate.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const CENTER: (f64, f64) = (5.0, 5.0);
const RADIUS: f64 = 1.5;

/// EWKB with an explicit SRID 0, which equals the declared SRID.
fn hex_polygon(bounds: [f64; 4]) -> String {
    let [x0, y0, x1, y1] = bounds;
    let mut bytes = vec![1u8];
    bytes.extend_from_slice(&(3u32 | 0x2000_0000).to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&5u32.to_le_bytes());
    for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)] {
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.extend_from_slice(&y.to_le_bytes());
    }
    bytes.iter().fold(String::new(), |mut text, byte| {
        write!(text, "{byte:02X}").unwrap();
        text
    })
}

fn fixture(tag: &str) -> Fixture {
    let directory = std::env::temp_dir().join(format!("sx-csv-query-{tag}-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut random = Random(0x00c5_7a11);
    let mut points = Vec::new();
    let mut text = String::from("id,name,lon,lat\n");
    let mut id = 0_i64;
    while points.len() < 3000 {
        id += 1;
        let name = format!("site {id}, \"block\" {}", id % 7);
        if id % 101 == 0 {
            // NULL ordinates: a NULL Point that matches nothing.
            writeln!(text, "{id},\"{}\",,", name.replace('"', "\"\"")).unwrap();
            points.push((id, name, None));
            continue;
        }
        let x: f64 = format!("{:.15}", 10.0 * random.unit()).parse().unwrap();
        let y: f64 = format!("{:.15}", 10.0 * random.unit()).parse().unwrap();
        // No point close to a zone edge or the query circle: the oracle's
        // decision is then independent of floating-point evaluation order.
        let edge = |v: f64| (v - v.round()).abs() < 1e-6;
        let distance = (x - CENTER.0).hypot(y - CENTER.1);
        if edge(x) || edge(y) || (distance - RADIUS).abs() < 1e-9 {
            continue;
        }
        writeln!(
            text,
            "{id},\"{}\",{x:.15},{y:.15}",
            name.replace('"', "\"\"")
        )
        .unwrap();
        points.push((id, name, Some((x, y))));
    }
    fs::write(directory.join("points.csv"), text).unwrap();

    // Unit-square zones with holes in the grid; WKT fields are quoted (they
    // hold the delimiter) and one is split across lines.
    let mut zones = Vec::new();
    let mut wkt = String::from("zone_id,label,boundary\n");
    let mut hex = String::from("zone_id,wkb\n");
    for zone in 0..100_i64 {
        if zone % 3 == 1 {
            continue;
        }
        let (x0, y0) = ((zone % 10) as f64, (zone / 10) as f64);
        let bounds = [x0, y0, x0 + 1.0, y0 + 1.0];
        let separator = if zone % 4 == 0 { ",\n" } else { ", " };
        writeln!(
            wkt,
            "{zone},\"zone {zone}, grid\",\"SRID=0;POLYGON(({x0} {y0}{separator}{} {y0}, {} {}, {x0} {}, {x0} {y0}))\"",
            x0 + 1.0,
            x0 + 1.0,
            y0 + 1.0,
            y0 + 1.0
        )
        .unwrap();
        writeln!(hex, "{zone},{}", hex_polygon(bounds)).unwrap();
        zones.push((zone, bounds));
    }
    fs::write(directory.join("zones.csv"), wkt).unwrap();
    fs::write(directory.join("zones_hex.csv"), hex).unwrap();
    Fixture {
        directory,
        points,
        zones,
    }
}

fn catalog(fixture: &Fixture, zones_hex: bool, srid: i32) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv(
            "pts",
            fixture.directory.join("points.csv"),
            CsvSourceOptions::new(
                CsvGeometry::PointXy {
                    x: "lon".into(),
                    y: "lat".into(),
                },
                srid,
            ),
        )
        .unwrap();
    let (file, geometry) = if zones_hex {
        (
            "zones_hex.csv",
            CsvGeometry::HexWkb {
                column: "wkb".into(),
            },
        )
    } else {
        (
            "zones.csv",
            CsvGeometry::Wkt {
                column: "boundary".into(),
            },
        )
    };
    catalog
        .insert_csv(
            "zones",
            fixture.directory.join(file),
            CsvSourceOptions::new(geometry, srid),
        )
        .unwrap();
    catalog
}

fn run(
    fixture: &Fixture,
    catalog: LocalFileCatalog,
    sql: &str,
) -> cugeo_geometry_execution::grouped_request::GroupedHostResult {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: fixture.directory.join("query.sql"),
        file_catalog: catalog,
    };
    execute_local_file_query(&request, &bootstrap)
        .unwrap_or_else(|error| panic!("CSV query must execute: {error}\n{sql}"))
}

const COUNT_SQL: &str = r#"SELECT z.zone_id AS zone, count(*) AS points
FROM pts p JOIN zones z
  ON ST_Within(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(z.geometry))
GROUP BY z.zone_id"#;

fn expected_counts(fixture: &Fixture) -> BTreeMap<i64, i64> {
    let mut counts = BTreeMap::new();
    for (_, _, point) in &fixture.points {
        let Some((x, y)) = point else { continue };
        for (zone, [x0, y0, x1, y1]) in &fixture.zones {
            if x > x0 && x < x1 && y > y0 && y < y1 {
                *counts.entry(*zone).or_insert(0) += 1;
            }
        }
    }
    counts
}

fn check_counts(fixture: &Fixture, zones_hex: bool) {
    let result = run(fixture, catalog(fixture, zones_hex, 0), COUNT_SQL);
    let columns = result.columns();
    let zones = columns[0].int64_values().unwrap();
    let counts = columns[1].int64_values().unwrap();
    let observed = zones
        .iter()
        .copied()
        .zip(counts.iter().copied())
        .collect::<BTreeMap<_, _>>();
    let expected = expected_counts(fixture);
    assert!(expected.len() > 50, "the oracle covers most zones");
    assert_eq!(observed, expected, "zone counts (hex zones: {zones_hex})");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_points_join_wkt_and_hex_wkb_zones() {
    let fixture = fixture("join");
    check_counts(&fixture, false);
    check_counts(&fixture, true);
    fs::remove_dir_all(&fixture.directory).ok();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_points_answer_a_distance_query() {
    let fixture = fixture("distance");
    let sql = format!(
        r#"SELECT p.id AS id, p.name AS name,
  ST_Distance(ST_GeomFromWKB(p.geometry), ST_GeomFromText('POINT ({} {})')) AS distance
FROM pts p
WHERE ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromText('POINT ({} {})'), {RADIUS})
ORDER BY distance ASC, id ASC
LIMIT 100000"#,
        CENTER.0, CENTER.1, CENTER.0, CENTER.1
    );
    let result = run(&fixture, catalog(&fixture, false, 0), &sql);
    let mut expected = fixture
        .points
        .iter()
        .filter_map(|(id, name, point)| {
            let (x, y) = (*point)?;
            let distance = (x - CENTER.0).hypot(y - CENTER.1);
            (distance <= RADIUS).then(|| (*id, name.clone(), distance))
        })
        .collect::<Vec<_>>();
    expected.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
    assert!(expected.len() > 100, "the oracle selects many points");
    assert_eq!(result.row_count(), expected.len() as u64);
    let columns = result.columns();
    let ids = columns[0].int64_values().unwrap();
    let names = columns[1].text_values().unwrap();
    let HostColumnValues::Float64(distances) = columns[2].values() else {
        panic!("distance is FLOAT64");
    };
    for (row, (id, name, distance)) in expected.iter().enumerate() {
        assert_eq!(ids[row], *id, "row {row} id");
        assert_eq!(&names[row], name, "row {row} name (quoted CSV text)");
        assert!(
            (distances[row] - distance).abs() <= 1e-12,
            "row {row} distance {} vs {distance}",
            distances[row]
        );
    }
    fs::remove_dir_all(&fixture.directory).ok();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_declared_srid_must_match_the_query() {
    let fixture = fixture("srid");
    let result = run(
        &fixture,
        catalog(&fixture, false, 4326),
        "SELECT id, name, ST_X(ST_GeomFromWKB(geometry)), ST_Y(geometry) FROM pts ORDER BY id",
    );
    assert_eq!(result.row_count(), fixture.points.len() as u64);
    let columns = result.columns();
    for (row, (id, name, point)) in fixture.points.iter().enumerate() {
        assert_eq!(columns[0].int64_values().unwrap()[row], *id);
        assert_eq!(&columns[1].text_values().unwrap()[row], name);
        for (column, ordinate) in [(2, point.map(|p| p.0)), (3, point.map(|p| p.1))] {
            let valid = columns[column]
                .validity()
                .is_none_or(|bytes| bytes[row] != 0);
            assert_eq!(valid, ordinate.is_some());
            if let Some(expected) = ordinate {
                let HostColumnValues::Float64(values) = columns[column].values() else {
                    panic!("ordinate is Float64")
                };
                assert_eq!(values[row].to_bits(), expected.to_bits());
            }
        }
    }
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let request = LocalFileQueryRequest {
        sql: "SELECT count(*) AS n FROM pts p WHERE ST_DWithin(ST_GeomFromWKB(p.geometry), \
              ST_GeomFromText('POINT (5 5)'), 1.0)"
            .to_owned(),
        sql_path: fixture.directory.join("query.sql"),
        file_catalog: catalog(&fixture, false, 4326),
    };
    let error = execute_local_file_query(&request, &bootstrap)
        .expect_err("SRID 0 in SQL over a source declared 4326 must fail");
    assert_eq!(
        codes(&error),
        Some(Codes {
            stage: FileQueryStage::Execution,
            layer: RejectionLayer::Native,
            native_status: Some("CUGEO_GEOMETRY_CUDF_MIXED_SRID"),
            refusal_class: None,
        }),
        "{error}"
    );
    fs::remove_dir_all(&fixture.directory).ok();
}

/// An EWKB row with SRID 4326 in a hex-WKB column declared with SRID 0 and
/// read through one-argument `ST_GeomFromWKB` needs encoded-SRID retention:
/// a missing capability with SQLSTATE 0A000. PostgreSQL accepts the encoded
/// SRID. The same row without an SRID answers.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_ewkb_srid_under_declared_srid_0_is_a_capability_gap() {
    const EWKB_4326: &str = "0101000020e6100000000000000000f03f0000000000000040";
    const WKB: &str = "0101000000000000000000f03f0000000000000040";
    const SQL: &str =
        "SELECT p.id AS id FROM pts p WHERE ST_Intersects(ST_GeomFromWKB(p.geometry), \
                       ST_GeomFromText('POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0))'))";
    let directory =
        std::env::temp_dir().join(format!("sx-csv-query-ewkb-srid-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let fixture = Fixture {
        directory: directory.clone(),
        points: Vec::new(),
        zones: Vec::new(),
    };
    let request = |row: &str| {
        let path = directory.join(format!("{row}.csv"));
        fs::write(&path, format!("id,wkb\n1,{row}\n")).unwrap();
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_csv(
                "pts",
                &path,
                CsvSourceOptions::new(
                    CsvGeometry::HexWkb {
                        column: "wkb".into(),
                    },
                    0,
                ),
            )
            .unwrap();
        LocalFileQueryRequest {
            sql: SQL.to_owned(),
            sql_path: directory.join("query.sql"),
            file_catalog: catalog,
        }
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let error = execute_local_file_query(&request(EWKB_4326), &bootstrap)
        .expect_err("an EWKB SRID under declared SRID 0 must fail");
    assert_eq!(
        codes(&error),
        Some(Codes {
            stage: FileQueryStage::InputLoad,
            layer: RejectionLayer::Native,
            native_status: Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
            refusal_class: Some(RefusalClass::MissingCapability),
        }),
        "{error}"
    );
    assert_eq!(error.sqlstate(), Some("0A000"), "{error}");
    assert_eq!(
        error.stage_failure().map(|failure| failure.sqlstate()),
        Some(Some("0A000")),
        "{error}"
    );
    let plain = run(&fixture, request(WKB).file_catalog, SQL);
    assert_eq!(plain.columns()[0].int64_values().unwrap(), &[1]);
    fs::remove_dir_all(&directory).unwrap();
}

/// Typed CSV geometry preserves decode rejections until the result needs them:
/// LIMIT 1 returns the valid first row; projection and WHERE needing the
/// malformed second row raise the input decode error. SRID 0 uses the same rule.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_declared_srid_rejections_follow_geometry_demand() {
    let directory =
        std::env::temp_dir().join(format!("sx-csv-query-typed-limit-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("ct.csv");
    fs::write(
        &path,
        "id,wkt\n1,POINT(0.5 0.5)\n2,POINT(1 2\n3,POINT(2.5 0.5)\n",
    )
    .unwrap();
    let request = |srid: i32, sql: &str| {
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_csv(
                "ct",
                &path,
                CsvSourceOptions::new(
                    CsvGeometry::Wkt {
                        column: "wkt".into(),
                    },
                    srid,
                ),
            )
            .unwrap();
        LocalFileQueryRequest {
            sql: sql.to_owned(),
            sql_path: directory.join("query.sql"),
            file_catalog: catalog,
        }
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for sql in [
        "SELECT id, ST_X(geometry) AS x FROM ct LIMIT 3",
        "SELECT id FROM ct WHERE ST_X(geometry) > 0 LIMIT 3",
    ] {
        let error = execute_local_file_query(&request(4326, sql), &bootstrap)
            .expect_err("a malformed row of a Geometry-typed CSV column fails the load");
        assert_eq!(
            codes(&error),
            Some(Codes {
                stage: FileQueryStage::InputLoad,
                layer: RejectionLayer::Native,
                native_status: Some("CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH"),
                refusal_class: None,
            }),
            "{sql}: {error}"
        );
    }
    let typed = execute_local_file_query(
        &request(4326, "SELECT id, ST_X(geometry) AS x FROM ct LIMIT 1"),
        &bootstrap,
    )
    .unwrap();
    assert_eq!(typed.columns()[0].int64_values().unwrap(), &[1]);
    let HostColumnValues::Float64(x) = typed.columns()[1].values() else {
        panic!("ST_X is Float64")
    };
    assert_eq!(&x[..], &[0.5]);
    let binary = execute_local_file_query(
        &request(
            0,
            "SELECT id, ST_X(ST_GeomFromWKB(geometry)) AS x FROM ct LIMIT 1",
        ),
        &bootstrap,
    )
    .unwrap_or_else(|error| panic!("the SRID 0 control must answer: {error}"));
    let columns = binary.columns();
    assert_eq!(columns[0].int64_values().unwrap(), &[1]);
    let HostColumnValues::Float64(x) = columns[1].values() else {
        panic!("ST_X is Float64")
    };
    assert_eq!(&x[..], &[0.5]);
    fs::remove_dir_all(&directory).unwrap();
}

/// A CSV source has no scan-filter pushdown: a text-equality WHERE reads the
/// whole file and the Filter selects the rows, NULL-geometry rows included.
/// The projected FLOAT64 ordinate column comes back bit-exact (NULL where the
/// row has no ordinates).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_text_equality_filters_after_a_complete_read() {
    let fixture = fixture("text-equality");
    // A quoted name holding the delimiter and a doubled quote, a row with
    // NULL ordinates, and a name no row has.
    for name in [
        "site 7, \"block\" 0".to_owned(),
        "site 101, \"block\" 3".to_owned(),
        "nobody".to_owned(),
    ] {
        let expected = fixture
            .points
            .iter()
            .filter(|(_, point_name, _)| *point_name == name)
            .map(|(id, _, point)| (*id, point.map(|(x, _)| x.to_bits())))
            .collect::<Vec<_>>();
        assert_eq!(
            expected.len(),
            usize::from(name != "nobody"),
            "oracle rows for {name}"
        );
        let sql = format!(
            "SELECT p.id AS id, p.lon AS lon FROM pts p WHERE p.name = '{}'",
            name.replace('\'', "''")
        );
        let result = run(&fixture, catalog(&fixture, false, 0), &sql);
        let columns = result.columns();
        let ids = columns[0].int64_values().unwrap();
        let HostColumnValues::Float64(lons) = columns[1].values() else {
            panic!("lon is FLOAT64");
        };
        let valid = |row: usize| columns[1].validity().is_none_or(|bytes| bytes[row] != 0);
        let mut got = (0..ids.len())
            .map(|row| (ids[row], valid(row).then(|| lons[row].to_bits())))
            .collect::<Vec<_>>();
        got.sort_unstable();
        assert_eq!(got, expected, "name = {name}");
    }
    fs::remove_dir_all(&fixture.directory).ok();
}

fn square(x0: f64, y0: f64, side: f64) -> String {
    let (x1, y1) = (x0 + side, y0 + side);
    format!("POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))")
}

/// LazyGrouped `(key, count, max)` rows of a result keyed by its first column.
fn grouped(
    result: &cugeo_geometry_execution::grouped_request::GroupedHostResult,
) -> BTreeMap<i64, (i64, i64)> {
    let columns = result.columns();
    let keys = columns[0].int64_values().unwrap();
    let counts = columns[1].int64_values().unwrap();
    let sums = columns[2].int64_values().unwrap();
    (0..keys.len())
        .map(|row| (keys[row], (counts[row], sums[row])))
        .collect()
}

/// One file mapped as several relations: the cached native source is keyed
/// by the path and the whole mapping, so every relation reads its own
/// geometry (a path-only key would hand the second relation the first one's
/// geometry column or mode).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn one_csv_file_mapped_as_several_relations() {
    let directory =
        std::env::temp_dir().join(format!("sx-csv-query-mappings-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    const ROWS: i64 = 20;
    // Row i: the lon/lat point and the WKT `site` point sit in cell i; the
    // WKT `cell` square covers cell (i + 1) % ROWS.
    let mut text = String::from("id,lon,lat,site,cell\n");
    for id in 0..ROWS {
        let x = id as f64;
        let next = ((id + 1) % ROWS) as f64;
        writeln!(
            text,
            "{id},{},0.5,POINT({} 0.25),\"{}\"",
            x + 0.5,
            x + 0.25,
            square(next, 0.0, 1.0)
        )
        .unwrap();
    }
    let path = directory.join("cells.csv");
    fs::write(&path, text).unwrap();
    let wkt = |column: &str| CsvGeometry::Wkt {
        column: column.into(),
    };
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv("sites", &path, CsvSourceOptions::new(wkt("site"), 0))
        .unwrap();
    catalog
        .insert_csv("cells", &path, CsvSourceOptions::new(wkt("cell"), 0))
        .unwrap();
    catalog
        .insert_csv(
            "points",
            &path,
            CsvSourceOptions::new(
                CsvGeometry::PointXy {
                    x: "lon".into(),
                    y: "lat".into(),
                },
                0,
            ),
        )
        .unwrap();
    let fixture = Fixture {
        directory: directory.clone(),
        points: Vec::new(),
        zones: Vec::new(),
    };
    // Cell i holds exactly the site and the point of row (i + 1) % ROWS.
    let expected = (0..ROWS)
        .map(|id| (id, (1, (id + 1) % ROWS)))
        .collect::<BTreeMap<_, _>>();
    // Two WKT columns of one file, then a lon/lat mapping of the same file.
    for left in ["sites", "points"] {
        let sql = format!(
            "SELECT c.id AS cell_id, count(*) AS n, max(p.id) AS inside \
             FROM {left} p JOIN cells c \
               ON ST_Within(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(c.geometry)) \
             GROUP BY c.id"
        );
        let result = run(&fixture, catalog.clone(), &sql);
        assert_eq!(grouped(&result), expected, "{left} within cells");
    }
    fs::remove_dir_all(&directory).ok();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_wkt_point_and_region_mix_executes() {
    let directory = std::env::temp_dir().join(format!("sx-csv-query-mix-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("mix.csv");
    fs::write(
        &path,
        "id,shape\n\
         1,POINT (1 2)\n\
         2,\"POLYGON ((0 0,10 0,10 10,0 10,0 0),(2 2,2 3,3 3,3 2,2 2))\"\n\
         3,POINT (-5.5 7.25)\n\
         4,\"POLYGON ((20 20,30 20,25 28,20 20))\"\n",
    )
    .unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv(
            "mix",
            &path,
            CsvSourceOptions::new(
                CsvGeometry::Wkt {
                    column: "shape".into(),
                },
                0,
            ),
        )
        .unwrap();
    let fixture = Fixture {
        directory: directory.clone(),
        points: Vec::new(),
        zones: Vec::new(),
    };
    let result = run(
        &fixture,
        catalog,
        "SELECT m.id AS id FROM mix m WHERE ST_Intersects(ST_GeomFromWKB(m.geometry), \
         ST_GeomFromText('POLYGON ((-6 0, 2 0, 2 8, -6 8, -6 0))'))",
    );
    let mut ids = result.columns()[0].int64_values().unwrap().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 2, 3]);
    fs::remove_dir_all(&directory).unwrap();
}

/// Expected EWKB and member counts are retained independent SQL captures.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_wkt_empty_members_match_postgis() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures");
    let read = |name: &str| -> Vec<Vec<String>> {
        fs::read_to_string(fixtures.join(name))
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| line.split('\t').map(str::to_owned).collect())
            .collect()
    };
    let members = read("empty-members-oracle.tsv");
    let functions = read("empty-members-functions-oracle.tsv");
    assert!(members.len() > 15 && members.len() == functions.len());
    let directory =
        std::env::temp_dir().join(format!("sx-csv-query-empty-members-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("members.csv");
    let mut csv = String::from("id,shape\n");
    let mut expected = String::new();
    for (id, (row, function)) in members.iter().zip(&functions).enumerate() {
        assert_eq!((&row[0], &row[1]), (&function[0], &function[1]));
        writeln!(csv, "{id},\"{}\"", row[1]).unwrap();
        writeln!(expected, "{id}\t{}\t{}", row[2].to_uppercase(), function[4]).unwrap();
    }
    fs::write(&path, csv).unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv(
            "members",
            &path,
            CsvSourceOptions::new(
                CsvGeometry::Wkt {
                    column: "shape".into(),
                },
                0,
            ),
        )
        .unwrap();
    let fixture = Fixture {
        directory: directory.clone(),
        points: Vec::new(),
        zones: Vec::new(),
    };
    let result = run(
        &fixture,
        catalog,
        "SELECT id, ST_GeomFromWKB(geometry) AS g, ST_NPoints(ST_GeomFromWKB(geometry)) AS n \
         FROM members ORDER BY id",
    );
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    assert_eq!(tsv.split_once('\n').map_or("", |(_, body)| body), expected);
    fs::remove_dir_all(&directory).unwrap();
}
