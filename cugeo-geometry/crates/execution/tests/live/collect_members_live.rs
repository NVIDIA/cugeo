// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Exact collection-member transport from an independent WKB host model.
//! Member order is free; nested Multi records, duplicates and EMPTY are exact.

use cugeo_geometry_execution::{
    data::HostColumnValues,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{collections::BTreeMap, fmt::Write as _, fs};

fn header(family: u32) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(family.to_le_bytes());
    bytes
}

fn point(x: f64, y: f64) -> Vec<u8> {
    let mut bytes = header(1);
    bytes.extend(x.to_le_bytes());
    bytes.extend(y.to_le_bytes());
    bytes
}

fn line(points: &[[f64; 2]]) -> Vec<u8> {
    let mut bytes = header(2);
    bytes.extend((points.len() as u32).to_le_bytes());
    for pair in points {
        for value in pair {
            bytes.extend(value.to_le_bytes());
        }
    }
    bytes
}

fn multi(family: u32, members: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = header(family);
    bytes.extend((members.len() as u32).to_le_bytes());
    for member in members {
        bytes.extend(member);
    }
    bytes
}

fn word(bytes: &[u8], at: &mut usize) -> u32 {
    let value = u32::from_le_bytes(bytes[*at..*at + 4].try_into().unwrap());
    *at += 4;
    value
}

fn record(bytes: &[u8], at: &mut usize) {
    assert_eq!(bytes[*at], 1);
    *at += 1;
    match word(bytes, at) {
        1 => *at += 16,
        2 => *at += word(bytes, at) as usize * 16,
        3 => {
            for _ in 0..word(bytes, at) {
                *at += word(bytes, at) as usize * 16;
            }
        }
        4..=7 => {
            for _ in 0..word(bytes, at) {
                record(bytes, at);
            }
        }
        other => panic!("unexpected WKB family {other}"),
    }
}

fn members(bytes: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&bytes[..5], &[1, 7, 0, 0, 0]);
    let mut at = 5;
    let mut out = Vec::new();
    for _ in 0..word(bytes, &mut at) {
        let start = at;
        record(bytes, &mut at);
        out.push(bytes[start..at].to_vec());
    }
    assert_eq!(at, bytes.len());
    out.sort();
    out
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn multi_and_mixed_collection_members_match_exact_wkb_model() {
    let mut polygon = header(3);
    polygon.extend(1u32.to_le_bytes());
    polygon.extend(&line(&[[0., 0.], [3., 0.], [0., 2.], [0., 0.]])[5..]);
    let p = point(1., 2.);
    let l = line(&[[0., 0.], [2., 3.]]);
    let mp = multi(4, &[p.clone(), point(2., 4.)]);
    let ml = multi(5, &[l.clone()]);
    let mg = multi(6, &[polygon.clone()]);
    let mut expected = BTreeMap::from([
        ("multipoint", vec![mp.clone(), mp.clone(), multi(4, &[])]),
        ("multiline", vec![ml.clone(), multi(5, &[])]),
        ("multipolygon", vec![mg.clone(), multi(6, &[])]),
        ("mixed", vec![p, l, polygon, mp, ml, mg, multi(4, &[])]),
    ]);
    let path =
        std::env::temp_dir().join(format!("cugeo-collect-members-{}.csv", std::process::id()));
    let mut csv = "id,grp,wkb\n".to_owned();
    for (index, (key, wkb)) in expected
        .iter()
        .flat_map(|(k, rows)| rows.iter().map(move |r| (k, r)))
        .enumerate()
    {
        write!(csv, "{index},{key},").unwrap();
        for byte in wkb {
            write!(csv, "{byte:02x}").unwrap();
        }
        csv.push('\n');
    }
    fs::write(&path, csv).unwrap();
    for rows in expected.values_mut() {
        rows.sort();
    }
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_csv(
                "members",
                &path,
                CsvSourceOptions::new(
                    CsvGeometry::HexWkb {
                        column: "wkb".into(),
                    },
                    0,
                ),
            )
            .unwrap();
        let request = LocalFileQueryRequest {
            sql: "SELECT grp, ST_Collect(ST_GeomFromWKB(geometry)) AS c, ST_AsText(ST_Collect(ST_GeomFromWKB(geometry))) AS text FROM members GROUP BY grp ORDER BY grp".into(),
            sql_path: path.clone(),
            file_catalog: catalog,
        };
        let result = execute_local_file_query_with_options(
            &request,
            &bootstrap,
            &[],
            SelectOptions::stage_route(fusion),
            &UniqueKeys::new(),
            0,
            None,
        )
        .unwrap();
        assert_eq!(result.row_count() as usize, expected.len());
        let columns = result.columns();
        let (
            HostColumnValues::Text(keys),
            HostColumnValues::Binary(values),
            HostColumnValues::Text(text),
        ) = (
            columns[0].values(),
            columns[1].values(),
            columns[2].values(),
        )
        else {
            panic!("collection output types")
        };
        for (row, (key, wanted)) in expected.iter().enumerate() {
            assert_eq!(&keys[row], key);
            assert_eq!(&members(&values[row]), wanted, "{key} {fusion:?}");
            assert!(
                text[row].starts_with("GEOMETRYCOLLECTION("),
                "{}",
                text[row]
            );
        }
    }
    fs::remove_file(path).unwrap();
}
