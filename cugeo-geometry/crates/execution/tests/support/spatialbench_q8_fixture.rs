// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable, dependency-free SpatialBench Q8 semantic acceptance data.
//!
//! The input rows retain the benchmark's physical source shape: geometries are
//! raw little-endian WKB, building keys require Int64, and building names are
//! nullable UTF-8. `cpu_oracle` deliberately evaluates those bytes rather than
//! sharing decoded geometry with an execution backend.

use std::cmp::Ordering;
use std::collections::BTreeMap;

/// SpatialBench's Q8 text from `spatialbench-queries/print_queries.py`.
pub const SQL: &str = "-- Q8: Count nearby pickups for each building within 500m radius\n\
SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count\n\
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) -- ~500m\n\
GROUP BY b.b_buildingkey, b.b_name\n\
ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC\n\
LIMIT 100 -- Return only the top 100 busiest buildings (bounded result set)";

pub const RADIUS: f64 = 0.0045;
pub const LIMIT: usize = 100;
pub const SHARED_KEY: i64 = 5_000_000_000;
pub const FIRST_SINGLETON_KEY: i64 = 3_000_000_000;
pub const SINGLETON_GROUPS: usize = 102;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripRow {
    pub pickup_wkb: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildingRow {
    pub building_key: i64,
    pub name: Option<String>,
    pub boundary_wkb: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultRow {
    pub building_key: i64,
    pub name: Option<String>,
    pub nearby_pickup_count: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    pub trips: Vec<TripRow>,
    pub buildings: Vec<BuildingRow>,
}

/// A compact generated corpus with 105 result groups and 112 point rows.
pub fn fixture() -> Fixture {
    let mut trips = Vec::new();
    let mut buildings = Vec::new();

    add_group(&mut trips, &mut buildings, SHARED_KEY, None, -30.0, 4);
    add_group(
        &mut trips,
        &mut buildings,
        SHARED_KEY,
        Some("Café 東京"),
        -20.0,
        3,
    );
    add_group(
        &mut trips,
        &mut buildings,
        SHARED_KEY,
        Some("Annex"),
        -10.0,
        3,
    );

    for offset in 0..SINGLETON_GROUPS {
        let key = FIRST_SINGLETON_KEY + offset as i64;
        let x = offset as f64 * 0.02;
        let name = if offset < 2 {
            "shared-name".to_owned()
        } else {
            format!("building-{key}")
        };
        add_group(&mut trips, &mut buildings, key, Some(&name), x, 1);
    }

    // An unmatched raw point proves that COUNT(*) follows the inner join.
    trips.push(TripRow {
        pickup_wkb: point_wkb(100.0, 100.0),
    });

    Fixture { trips, buildings }
}

/// Independent CPU reference for the join, two-column group, order, and limit.
pub fn cpu_oracle(input: &Fixture, limit: usize) -> Result<Vec<ResultRow>, String> {
    let points = input
        .trips
        .iter()
        .map(|row| decode_point(&row.pickup_wkb))
        .collect::<Result<Vec<_>, _>>()?;
    let polygons = input
        .buildings
        .iter()
        .map(|row| decode_polygon(&row.boundary_wkb))
        .collect::<Result<Vec<_>, _>>()?;

    let mut counts: BTreeMap<(i64, Option<String>), i64> = BTreeMap::new();
    for point in points {
        for (building, polygon) in input.buildings.iter().zip(&polygons) {
            if point_polygon_distance_squared(point, polygon) <= RADIUS * RADIUS {
                *counts
                    .entry((building.building_key, building.name.clone()))
                    .or_default() += 1;
            }
        }
    }

    let mut rows = counts
        .into_iter()
        .map(|((building_key, name), nearby_pickup_count)| ResultRow {
            building_key,
            name,
            nearby_pickup_count,
        })
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| {
        right
            .nearby_pickup_count
            .cmp(&left.nearby_pickup_count)
            .then_with(|| left.building_key.cmp(&right.building_key))
    });
    rows.truncate(limit);
    Ok(rows)
}

/// Validate exact rows and the benchmark's declared partial order.
///
/// Names do not break ties when count and key are equal, so peer rows may occur
/// in either order. This fixture keeps that peer tie away from the LIMIT edge.
pub fn validate_result(actual: &[ResultRow], expected: &[ResultRow]) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "Q8 returned {} rows, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for pair in actual.windows(2) {
        if pair[0].nearby_pickup_count < pair[1].nearby_pickup_count
            || (pair[0].nearby_pickup_count == pair[1].nearby_pickup_count
                && pair[0].building_key > pair[1].building_key)
        {
            return Err("Q8 rows violate count DESC, building key ASC".into());
        }
    }

    let canonicalize = |rows: &[ResultRow]| {
        let mut rows = rows.to_vec();
        rows.sort_by(|left, right| {
            left.building_key
                .cmp(&right.building_key)
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left.nearby_pickup_count.cmp(&right.nearby_pickup_count))
        });
        rows
    };
    if canonicalize(actual) != canonicalize(expected) {
        return Err("Q8 rows differ from the CPU oracle".into());
    }
    Ok(())
}

fn add_group(
    trips: &mut Vec<TripRow>,
    buildings: &mut Vec<BuildingRow>,
    building_key: i64,
    name: Option<&str>,
    center_x: f64,
    count: usize,
) {
    buildings.push(BuildingRow {
        building_key,
        name: name.map(str::to_owned),
        boundary_wkb: square_wkb(center_x, 0.0, 0.001),
    });
    for index in 0..count {
        trips.push(TripRow {
            pickup_wkb: point_wkb(center_x, index as f64 * 0.0001),
        });
    }
}

fn point_wkb(x: f64, y: f64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(21);
    bytes.push(1);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.extend_from_slice(&y.to_le_bytes());
    bytes
}

fn square_wkb(center_x: f64, center_y: f64, half_width: f64) -> Vec<u8> {
    let vertices = [
        (center_x - half_width, center_y - half_width),
        (center_x + half_width, center_y - half_width),
        (center_x + half_width, center_y + half_width),
        (center_x - half_width, center_y + half_width),
        (center_x - half_width, center_y - half_width),
    ];
    let mut bytes = Vec::with_capacity(93);
    bytes.push(1);
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&(vertices.len() as u32).to_le_bytes());
    for (x, y) in vertices {
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.extend_from_slice(&y.to_le_bytes());
    }
    bytes
}

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
}

fn decode_point(bytes: &[u8]) -> Result<Point, String> {
    let mut reader = WkbReader::new(bytes);
    reader.header(1)?;
    let point = Point {
        x: reader.f64()?,
        y: reader.f64()?,
    };
    reader.finish()?;
    Ok(point)
}

fn decode_polygon(bytes: &[u8]) -> Result<Vec<Point>, String> {
    let mut reader = WkbReader::new(bytes);
    reader.header(3)?;
    let rings = reader.u32()?;
    if rings != 1 {
        return Err(format!("fixture polygon has {rings} rings, expected one"));
    }
    let vertex_count = reader.u32()? as usize;
    if vertex_count < 4 {
        return Err("fixture polygon ring has fewer than four vertices".into());
    }
    let mut vertices = Vec::with_capacity(vertex_count);
    for _ in 0..vertex_count {
        vertices.push(Point {
            x: reader.f64()?,
            y: reader.f64()?,
        });
    }
    reader.finish()?;
    Ok(vertices)
}

struct WkbReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> WkbReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn header(&mut self, expected_type: u32) -> Result<(), String> {
        if self.take(1)? != [1] {
            return Err("fixture WKB must be little-endian".into());
        }
        let actual_type = self.u32()?;
        if actual_type != expected_type {
            return Err(format!(
                "fixture WKB type {actual_type}, expected {expected_type}"
            ));
        }
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "invalid u32 WKB field")?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| "invalid f64 WKB field")?;
        Ok(f64::from_le_bytes(bytes))
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| "WKB offset overflow".to_owned())?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| "truncated fixture WKB".to_owned())?;
        self.offset = end;
        Ok(value)
    }

    fn finish(&self) -> Result<(), String> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err("trailing fixture WKB bytes".into())
        }
    }
}

fn point_polygon_distance_squared(point: Point, polygon: &[Point]) -> f64 {
    let mut inside = false;
    let mut minimum = f64::INFINITY;
    for edge in polygon.windows(2) {
        let (start, end) = (edge[0], edge[1]);
        if (start.y > point.y) != (end.y > point.y)
            && point.x < (end.x - start.x) * (point.y - start.y) / (end.y - start.y) + start.x
        {
            inside = !inside;
        }
        minimum = minimum.min(point_segment_distance_squared(point, start, end));
    }
    if inside || minimum.total_cmp(&0.0) == Ordering::Equal {
        0.0
    } else {
        minimum
    }
}

fn point_segment_distance_squared(point: Point, start: Point, end: Point) -> f64 {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let denominator = dx * dx + dy * dy;
    let t = if denominator == 0.0 {
        0.0
    } else {
        (((point.x - start.x) * dx + (point.y - start.y) * dy) / denominator).clamp(0.0, 1.0)
    };
    let nearest_x = start.x + t * dx;
    let nearest_y = start.y + t * dy;
    (point.x - nearest_x).powi(2) + (point.y - nearest_y).powi(2)
}
