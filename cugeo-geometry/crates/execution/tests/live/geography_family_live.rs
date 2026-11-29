// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{CsvGeometry, CsvSourceOptions, FileRelation, LocalFileCatalog},
};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write as _, fs};

const INPUTS: &str = include_str!("../../../../tests/fixtures/geography-families/inputs.json");
const MINIMA: &str =
    include_str!("../../../../tests/fixtures/geography-families/independent-minima.jsonl");
const WITNESS: &str =
    include_str!("../../../../tests/fixtures/geography-families/shape-witness-rows.jsonl");
const ADJACENT_CAPTURE: &str = include_str!(
    "../../../../backends/cuda/tests/geometry/fixtures/spheroid-radius/native-cases.jsonl"
);
const RADIUS_MANIFEST: &str =
    include_str!("../../../../backends/cuda/tests/geometry/fixtures/spheroid-radius/manifest.json");

const EQUATOR: &str =
    include_str!("../../../../backends/cuda/tests/geometry/fixtures/spheroid-arcs/equator.tsv");

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_family_metrics_match_whole_rows() {
    check_geography_family_metrics(Fusion::Enabled);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_family_metrics_match_whole_rows_unfused() {
    check_geography_family_metrics(Fusion::Disabled);
}

fn check_geography_family_metrics(fusion: Fusion) {
    let inputs: Value = serde_json::from_str(INPUTS).unwrap();
    let shapes = inputs["shapes"].as_object().unwrap();
    let minima: BTreeMap<(String, String), Value> = MINIMA
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).unwrap();
            let key = (
                row["left"].as_str().unwrap().into(),
                row["right"].as_str().unwrap().into(),
            );
            (key, row)
        })
        .collect();
    assert_eq!(minima.len(), shapes.len() * shapes.len());
    let witness: Value = serde_json::from_str(WITNESS.lines().next().unwrap()).unwrap();
    let capture = |name: &str| {
        ADJACENT_CAPTURE
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .find(|row| row[0].as_str() == Some(name))
            .unwrap()
    };
    let radius_manifest: Value = serde_json::from_str(RADIUS_MANIFEST).unwrap();
    let witnesses = radius_manifest["adjacent_witnesses"].as_array().unwrap();
    assert!(!witnesses.is_empty());
    let adjacent: Vec<_> = witnesses
        .iter()
        .map(|name| {
            let name = name.as_str().unwrap();
            (
                name,
                capture(&format!("{name}-below")),
                capture(&format!("{name}-above")),
            )
        })
        .collect();
    let radius_bits =
        |row: &Value| f64::from_bits(u64::from_str_radix(row[3].as_str().unwrap(), 16).unwrap());

    let mut csv = String::from("id,group_id,location\n");
    for (name, shape) in shapes {
        writeln!(
            csv,
            "{name},matrix,{}",
            shape["ewkb"].as_str().unwrap_or("")
        )
        .unwrap();
    }
    for (id, field, group) in [
        ("witness-point", "left_ewkb", "witness"),
        ("witness-multiline", "right_ewkb", "witness"),
    ] {
        writeln!(csv, "{id},{group},{}", witness[field].as_str().unwrap()).unwrap();
    }
    for (name, below, _) in &adjacent {
        for (side, field) in [("left", 1), ("right", 2)] {
            writeln!(
                csv,
                "{name}-{side},{name},{}",
                below[field].as_str().unwrap()
            )
            .unwrap();
        }
    }
    let gaps: Vec<_> = EQUATOR
        .lines()
        .map(|line| line.split_ascii_whitespace().collect::<Vec<_>>())
        .filter(|fields| fields[0] == "positive-gap-5e-324")
        .collect();
    assert_eq!(gaps.len(), 2);
    for gap in &gaps {
        assert_eq!(gap.len(), 12);
        assert_eq!(gap[..9], gaps[0][..9]);
    }
    for (id, ordinates) in [("equator", &gaps[0][1..5]), ("offset", &gaps[0][5..9])] {
        let mut bytes = vec![1u8];
        for word in [0x2000_0002u32, 4326, 2] {
            bytes.extend(word.to_le_bytes());
        }
        for ordinate in ordinates {
            bytes.extend(ordinate.parse::<f64>().unwrap().to_le_bytes());
        }
        write!(csv, "gap-{id},equator-gap,").unwrap();
        for byte in bytes {
            write!(csv, "{byte:02x}").unwrap();
        }
        csv.push('\n');
    }
    let directory = std::env::temp_dir().join(format!(
        "geography-metric-families-{}-{fusion:?}",
        std::process::id()
    ));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("rows.csv");
    fs::write(&path, csv).unwrap();
    let mut raw = LocalFileCatalog::new();
    raw.insert_csv(
        "family",
        path,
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
            "SELECT id,group_id,geometry::geography AS g FROM family",
            &raw,
            ResultGeometryEncoding::Auto,
        )
        .unwrap_or_else(|error| panic!("{fusion:?} geography construction: {error:?}"));
    let registered = session.register_result(&result, &[]).unwrap();
    eprintln!("{fusion:?} registered the WGS84 geography result");
    let mut typed = LocalFileCatalog::new();
    typed
        .insert_registered(FileRelation::new("geos").unwrap(), registered)
        .unwrap();

    let subnormal = |hex: &str| {
        let bits = hex
            .strip_prefix("0x0.")
            .unwrap()
            .strip_suffix("p-1022")
            .unwrap();
        f64::from_bits(u64::from_str_radix(bits, 16).unwrap())
    };
    assert_eq!((gaps[0][9], gaps[1][9]), ("0", "1"));
    for gap in gaps {
        let spheroid = gap[9] == "0";
        let (below, above) = (subnormal(gap[10]), subnormal(gap[11]));
        assert!(below > 0. && below.to_bits() + 1 == above.to_bits());
        let mut result = session
            .execute(
                &format!(
                    "SELECT a.id AS lhs,b.id AS rhs,ST_Distance(a.g,b.g,{spheroid}) AS meters,
                     ST_DWithin(a.g,b.g,0,{spheroid}) AS zero,
                     ST_DWithin(a.g,b.g,CAST({below:.17e} AS DOUBLE PRECISION),{spheroid}) AS below,
                     ST_DWithin(a.g,b.g,CAST({above:.17e} AS DOUBLE PRECISION),{spheroid}) AS above,
                     ST_DWithin(a.g,b.g,1,{spheroid}) AS coarse
                     FROM geos a INNER JOIN geos b ON a.group_id=b.group_id
                     WHERE a.group_id='equator-gap' AND a.id<>b.id ORDER BY lhs,rhs"
                ),
                &typed,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap_or_else(|error| {
                panic!("{fusion:?} equator gap with spheroid={spheroid}: {error:?}")
            });
        let mut output = Vec::new();
        write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("lhs\trhs\tmeters\tzero\tbelow\tabove\tcoarse")
        );
        for (left, right) in [("gap-equator", "gap-offset"), ("gap-offset", "gap-equator")] {
            let values: Vec<_> = lines.next().unwrap().split('\t').collect();
            assert_eq!(&values[..2], &[left, right]);
            let meters: f64 = values[2].parse().unwrap();
            assert!(
                meters > 0. && (meters - below).abs() <= f64::from_bits(1),
                "{meters}"
            );
            assert_eq!(&values[3..], &["false", "false", "true", "true"]);
        }
        assert_eq!(lines.next(), None);
    }

    for (spheroid, distance_field, tolerance) in
        [(true, "spheroid_m", 32e-6), (false, "sphere_m", 1e-6)]
    {
        let mut result = session
            .execute(
                &format!(
                    "SELECT a.id AS lhs,b.id AS rhs,ST_Distance(a.g,b.g,{spheroid}) AS meters,
                 ST_DWithin(a.g,b.g,0,{spheroid}) AS zero,
                 ST_DWithin(a.g,b.g,250000,{spheroid}) AS near,
                 ST_DWithin(a.g,b.g,21000000,{spheroid}) AS global
                 FROM geos a INNER JOIN geos b ON a.group_id=b.group_id
                 WHERE a.group_id='matrix' ORDER BY lhs,rhs"
                ),
                &typed,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap_or_else(|error| panic!("{fusion:?} {distance_field}: {error:?}"));
        let mut output = Vec::new();
        write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("lhs\trhs\tmeters\tzero\tnear\tglobal"));
        let mut seen = BTreeMap::new();
        for line in lines {
            let values: Vec<&str> = line.split('\t').collect();
            assert_eq!(values.len(), 6);
            let key = (values[0].to_owned(), values[1].to_owned());
            let expected = minima[&key][distance_field].as_f64();
            if let Some(expected) = expected {
                let meters: f64 = values[2].parse().unwrap();
                assert!(
                    (meters - expected).abs() <= tolerance,
                    "{key:?} {distance_field}: {meters} != {expected}"
                );
            } else {
                assert_eq!(values[2], "\\N", "{key:?} {distance_field}");
            }
            for (i, radius) in [0., 250000., 21000000.].into_iter().enumerate() {
                let wanted = if key.0 == "point-null" || key.1 == "point-null" {
                    "\\N"
                } else if expected.is_some_and(|meters| meters <= radius) {
                    "true"
                } else {
                    "false"
                };
                assert_eq!(
                    values[3 + i],
                    wanted,
                    "{key:?} {distance_field}, radius {radius}"
                );
            }
            assert!(seen.insert(key, ()).is_none());
        }
        assert_eq!(seen.len(), minima.len());
        eprintln!(
            "{fusion:?} {distance_field}: {} complete family pairs",
            seen.len()
        );
    }

    let mut result = session
        .execute(
            "SELECT ST_Distance(a.g,b.g) AS meters,ST_DWithin(a.g,b.g,15950) AS within,
                    ST_DWithin(a.g,b.g,15928.108674301177) AS adjacent_below,
                    ST_DWithin(a.g,b.g,15928.108674301178) AS adjacent_above
             FROM geos a INNER JOIN geos b ON a.group_id=b.group_id
             WHERE a.id='witness-point' AND b.id='witness-multiline'",
            &typed,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    let mut output = Vec::new();
    write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    let values: Vec<&str> = text.lines().nth(1).unwrap().split('\t').collect();
    assert!((values[0].parse::<f64>().unwrap() - 15928.108674301177).abs() <= 32e-6);
    assert_eq!(&values[1..], &["true", "false", "true"]);
    assert_eq!(text.lines().count(), 2);

    for (name, below, above) in &adjacent {
        let (below, above) = (radius_bits(below), radius_bits(above));
        let mut result = session
            .execute(
                &format!(
                    "SELECT a.id AS lhs,ST_DWithin(a.g,b.g,CAST({below:.17e} AS DOUBLE PRECISION)) AS below,
                        ST_DWithin(a.g,b.g,CAST({above:.17e} AS DOUBLE PRECISION)) AS above
                 FROM geos a INNER JOIN geos b ON a.group_id=b.group_id
                 WHERE a.group_id='{name}' AND a.id<>b.id ORDER BY lhs"
                ),
                &typed,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap_or_else(|error| panic!("{fusion:?} {name} geography radii: {error:?}"));
        let mut output = Vec::new();
        write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output)
                .unwrap()
                .lines()
                .collect::<Vec<_>>(),
            [
                "lhs\tbelow\tabove".to_owned(),
                format!("{name}-left\tfalse\ttrue"),
                format!("{name}-right\tfalse\ttrue")
            ]
        );
    }
    fs::remove_file(directory.join("rows.csv")).unwrap();
    fs::remove_dir(directory).unwrap();
}
