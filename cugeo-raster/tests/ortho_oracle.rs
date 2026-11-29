// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable analytic expectations for the future RPC/DEM orthorectification path.
//!
//! The RPC checks exercise the available sensor foundation. Terrain, ROI, and
//! tiled execution checks deliberately validate only the independent fixture
//! package until those production APIs exist; they must not be read as an
//! orthorectification implementation test.

use cugeo_raster::{RpcModel, GEOTIFF_RPC_VALUE_COUNT};
use std::collections::HashSet;

const IDENTITY_RPC: &str = include_str!("data/ortho/identity.rpc");
const HEIGHT_RPC: &str = include_str!("data/ortho/height_sensitive.rpc");
const CUBIC_RPC: &str = include_str!("data/ortho/cubic_terms.rpc");
const ORTHO_RPC: &str = include_str!("data/ortho/ortho_height.rpc");
const SENSOR_CASES: &str = include_str!("data/ortho/sensor_expectations.csv");
const DEM: &str = include_str!("data/ortho/dem_i16.csv");
const SOURCE: &str = include_str!("data/ortho/source_u16.csv");
const TERRAIN_CASES: &str = include_str!("data/ortho/terrain_bilinear_expectations.csv");
const ORTHO_CASES: &str = include_str!("data/ortho/ortho_nearest_expectations.csv");
const EXPECTED_PIXELS: &str = include_str!("data/ortho/ortho_expected_u16.csv");
const EXPECTED_STATUS: &str = include_str!("data/ortho/ortho_expected_status.csv");
const TILE_CASES: &str = include_str!("data/ortho/tile_expectations.csv");

fn rpc_term_index(name: &str) -> Option<usize> {
    [
        "1", "L", "P", "H", "LP", "LH", "PH", "L2", "P2", "H2", "LPH", "L3", "LP2", "LH2", "L2P",
        "P3", "PH2", "L2H", "P2H", "H3",
    ]
    .iter()
    .position(|term| *term == name)
}

fn parse_sparse_rpc(text: &str) -> Result<[f64; GEOTIFF_RPC_VALUE_COUNT], String> {
    let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    let mut assigned = HashSet::new();
    for (line_number, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, raw_value) = line
            .split_once('=')
            .ok_or_else(|| format!("line {} has no '='", line_number + 1))?;
        let value = raw_value
            .parse::<f64>()
            .map_err(|error| format!("line {}: {error}", line_number + 1))?;
        let index = match key {
            "LINE_OFF" => 2,
            "SAMP_OFF" => 3,
            "LAT_OFF" => 4,
            "LONG_OFF" => 5,
            "HEIGHT_OFF" => 6,
            "LINE_SCALE" => 7,
            "SAMP_SCALE" => 8,
            "LAT_SCALE" => 9,
            "LONG_SCALE" => 10,
            "HEIGHT_SCALE" => 11,
            coefficient => {
                let (family, term) = coefficient
                    .split_once('.')
                    .ok_or_else(|| format!("unknown RPC key {coefficient}"))?;
                let base = match family {
                    "LINE_NUM" => 12,
                    "LINE_DEN" => 32,
                    "SAMP_NUM" => 52,
                    "SAMP_DEN" => 72,
                    _ => return Err(format!("unknown coefficient family {family}")),
                };
                base + rpc_term_index(term).ok_or_else(|| format!("unknown RPC term {term}"))?
            }
        };
        if !assigned.insert(index) {
            return Err(format!("duplicate RPC value at tag index {index}"));
        }
        values[index] = value;
    }
    for index in 2..=11 {
        if !assigned.contains(&index) {
            return Err(format!("missing required RPC tag index {index}"));
        }
    }
    Ok(values)
}

fn rpc_model(name: &str) -> RpcModel {
    let text = match name {
        "identity" => IDENTITY_RPC,
        "height_sensitive" => HEIGHT_RPC,
        "cubic_terms" => CUBIC_RPC,
        "ortho_height" => ORTHO_RPC,
        other => panic!("unknown analytic model {other}"),
    };
    RpcModel::from_geotiff_tag(&parse_sparse_rpc(text).unwrap()).unwrap()
}

fn data_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

fn parse_matrix_i64(text: &str) -> Vec<Vec<i64>> {
    data_lines(text)
        .map(|line| {
            line.split(',')
                .map(|value| value.parse::<i64>().unwrap())
                .collect()
        })
        .collect()
}

fn parse_optional_f64(value: &str) -> Option<f64> {
    (value != "NA").then(|| value.parse().unwrap())
}

fn parse_optional_usize(value: &str) -> Option<usize> {
    (value != "NA").then(|| value.parse().unwrap())
}

#[derive(Debug)]
struct OrthoCase {
    row: usize,
    column: usize,
    terrain_result: String,
    height: Option<f64>,
    sample_corner: Option<f64>,
    line_corner: Option<f64>,
    source_x: Option<usize>,
    source_y: Option<usize>,
    expected: u16,
    status: u8,
}

fn ortho_cases() -> Vec<OrthoCase> {
    data_lines(ORTHO_CASES)
        .skip(1)
        .map(|line| {
            let fields: Vec<_> = line.split(',').collect();
            assert_eq!(fields.len(), 10);
            OrthoCase {
                row: fields[0].parse().unwrap(),
                column: fields[1].parse().unwrap(),
                terrain_result: fields[2].to_owned(),
                height: parse_optional_f64(fields[3]),
                sample_corner: parse_optional_f64(fields[4]),
                line_corner: parse_optional_f64(fields[5]),
                source_x: parse_optional_usize(fields[6]),
                source_y: parse_optional_usize(fields[7]),
                expected: fields[8].parse().unwrap(),
                status: fields[9].parse().unwrap(),
            }
        })
        .collect()
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "actual {actual:?}, expected {expected:?}"
    );
}

#[test]
fn rpc_models_match_symbolically_reduced_sensor_expectations() {
    for line in data_lines(SENSOR_CASES).skip(1) {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 7, "case row: {line}");
        let model = rpc_model(fields[1]);
        let actual = model
            .ground_to_pixel(
                fields[2].parse().unwrap(),
                fields[3].parse().unwrap(),
                fields[4].parse().unwrap(),
            )
            .unwrap();
        assert_close(actual.0, fields[5].parse().unwrap());
        assert_close(actual.1, fields[6].parse().unwrap());
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum TerrainResult {
    Valid,
    Nodata,
    Coverage,
}

fn analytic_strict_bilinear(
    dem: &[Vec<i64>],
    x_corner: f64,
    y_corner: f64,
) -> (TerrainResult, Option<f64>) {
    let x = x_corner - 0.5;
    let y = y_corner - 0.5;
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let fractions = (x - x0 as f64, y - y0 as f64);
    let contributors = [
        (x0, y0, (1.0 - fractions.0) * (1.0 - fractions.1)),
        (x0 + 1, y0, fractions.0 * (1.0 - fractions.1)),
        (x0, y0 + 1, (1.0 - fractions.0) * fractions.1),
        (x0 + 1, y0 + 1, fractions.0 * fractions.1),
    ];
    let mut height = 0.0;
    for (column, row, weight) in contributors {
        if weight == 0.0 {
            continue;
        }
        if row < 0 || column < 0 || row as usize >= dem.len() || column as usize >= dem[0].len() {
            return (TerrainResult::Coverage, None);
        }
        let value = dem[row as usize][column as usize];
        if value == -9999 {
            return (TerrainResult::Nodata, None);
        }
        height += value as f64 * weight;
    }
    (TerrainResult::Valid, Some(height))
}

#[test]
fn terrain_expectations_cover_relief_nodata_coverage_and_zero_weight_edges() {
    let dem = parse_matrix_i64(DEM);
    assert_eq!(
        dem,
        vec![vec![0, 2, 4, 6], vec![2, 4, -9999, 8], vec![4, 6, 8, 10]]
    );

    let mut observed = HashSet::new();
    for line in data_lines(TERRAIN_CASES).skip(1) {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 5);
        let expected_result = match fields[4] {
            "valid" => TerrainResult::Valid,
            "nodata" => TerrainResult::Nodata,
            "coverage" => TerrainResult::Coverage,
            other => panic!("unknown terrain result {other}"),
        };
        observed.insert(expected_result);
        let (actual_result, actual_height) =
            analytic_strict_bilinear(&dem, fields[1].parse().unwrap(), fields[2].parse().unwrap());
        assert_eq!(actual_result, expected_result, "terrain case {}", fields[0]);
        match (actual_height, parse_optional_f64(fields[3])) {
            (Some(actual), Some(expected)) => assert_close(actual, expected),
            (None, None) => {}
            mismatch => panic!("height mismatch for {}: {mismatch:?}", fields[0]),
        }
    }
    assert_eq!(observed.len(), 3);
}

#[test]
fn relief_geometry_and_known_source_pixels_match_stored_oracle() {
    let model = rpc_model("ortho_height");
    let source = parse_matrix_i64(SOURCE);
    let cases = ortho_cases();
    assert_eq!(cases.len(), 20);

    for (index, case) in cases.iter().enumerate() {
        assert_eq!((case.row, case.column), (index / 5, index % 5));
        match case.terrain_result.as_str() {
            "valid" => {
                let actual = model
                    .ground_to_pixel(case.column as f64, case.row as f64, case.height.unwrap())
                    .unwrap();
                assert_close(actual.0, case.sample_corner.unwrap());
                assert_close(actual.1, case.line_corner.unwrap());
                assert_eq!(actual.0.floor() as usize, case.source_x.unwrap());
                assert_eq!(actual.1.floor() as usize, case.source_y.unwrap());
                if case.status == 0 {
                    assert_eq!(
                        source[case.source_y.unwrap()][case.source_x.unwrap()] as u16,
                        case.expected
                    );
                } else {
                    assert_eq!(case.status, 1);
                    assert!(case.source_x.unwrap() >= source[0].len());
                    assert_eq!(case.expected, 65535);
                }
            }
            "nodata" | "coverage" => {
                assert_eq!(case.status, 4);
                assert_eq!(case.expected, 65535);
                assert!(case.height.is_none());
                assert!(case.sample_corner.is_none());
                assert!(case.line_corner.is_none());
                assert!(case.source_x.is_none());
                assert!(case.source_y.is_none());
            }
            other => panic!("unknown terrain result {other}"),
        }
    }
}

#[derive(Debug)]
struct TileCase {
    destination_x: usize,
    destination_y: usize,
    destination_width: usize,
    destination_height: usize,
    source: (usize, usize, usize, usize),
}

fn tile_cases() -> Vec<TileCase> {
    data_lines(TILE_CASES)
        .skip(1)
        .map(|line| {
            let fields: Vec<_> = line.split(',').collect();
            assert_eq!(fields.len(), 9);
            TileCase {
                destination_x: fields[1].parse().unwrap(),
                destination_y: fields[2].parse().unwrap(),
                destination_width: fields[3].parse().unwrap(),
                destination_height: fields[4].parse().unwrap(),
                source: (
                    fields[5].parse().unwrap(),
                    fields[6].parse().unwrap(),
                    fields[7].parse().unwrap(),
                    fields[8].parse().unwrap(),
                ),
            }
        })
        .collect()
}

fn expected_source_window<'a>(
    cases: impl Iterator<Item = &'a OrthoCase>,
) -> (usize, usize, usize, usize) {
    let coordinates: Vec<_> = cases
        .filter(|case| case.status == 0)
        .map(|case| (case.source_x.unwrap(), case.source_y.unwrap()))
        .collect();
    if coordinates.is_empty() {
        return (0, 0, 0, 0);
    }
    let min_x = coordinates.iter().map(|point| point.0).min().unwrap();
    let max_x = coordinates.iter().map(|point| point.0).max().unwrap();
    let min_y = coordinates.iter().map(|point| point.1).min().unwrap();
    let max_y = coordinates.iter().map(|point| point.1).max().unwrap();
    (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

#[test]
fn whole_and_partial_tiles_share_pixels_status_validity_and_exact_rois() {
    let pixels = parse_matrix_i64(EXPECTED_PIXELS);
    let statuses = parse_matrix_i64(EXPECTED_STATUS);
    let cases = ortho_cases();
    assert_eq!(pixels.len(), 4);
    assert_eq!(statuses.len(), 4);
    assert!(pixels.iter().all(|row| row.len() == 5));
    assert!(statuses.iter().all(|row| row.len() == 5));

    for case in &cases {
        assert_eq!(pixels[case.row][case.column], case.expected as i64);
        assert_eq!(statuses[case.row][case.column], case.status as i64);
    }
    let validity =
        statuses
            .iter()
            .flatten()
            .enumerate()
            .fold([0u8; 3], |mut bitmap, (index, status)| {
                if *status == 0 {
                    bitmap[index / 8] |= 1 << (index % 8);
                }
                bitmap
            });
    assert_eq!(validity, [0x6f, 0x1d, 0x00]);

    let tiles = tile_cases();
    assert_eq!(tiles.len(), 5);
    assert_eq!(
        expected_source_window(cases.iter()),
        tiles[0].source,
        "whole-image source ROI"
    );

    let mut coverage = [0u8; 20];
    let mut tiled_pixels = [0u16; 20];
    let mut tiled_status = [u8::MAX; 20];
    for tile in &tiles[1..] {
        let contained = cases.iter().filter(|case| {
            case.column >= tile.destination_x
                && case.column < tile.destination_x + tile.destination_width
                && case.row >= tile.destination_y
                && case.row < tile.destination_y + tile.destination_height
        });
        assert_eq!(expected_source_window(contained.clone()), tile.source);
        for case in contained {
            let index = case.row * 5 + case.column;
            coverage[index] += 1;
            tiled_pixels[index] = case.expected;
            tiled_status[index] = case.status;
        }
    }
    assert_eq!(coverage, [1; 20]);
    assert_eq!(
        tiled_pixels.as_slice(),
        pixels
            .iter()
            .flatten()
            .map(|value| *value as u16)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tiled_status.as_slice(),
        statuses
            .iter()
            .flatten()
            .map(|value| *value as u8)
            .collect::<Vec<_>>()
    );
    assert!(tiles[1..].iter().any(|tile| tile.destination_width < 3));
}
