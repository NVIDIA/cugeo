// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a test compares an overlay's result cell with the reference's:
//! an EWKB XY Point, LineString, Polygon, Multi* or GeometryCollection after
//! normalizing what the overlay contract leaves open (each ring starts at
//! its least vertex, holes and a collection's members are sorted; types,
//! ring orientation and vertex counts compare exactly, and each vertex is
//! the reference's or within `overlay_tolerance::vertex_within` of it, S the
//! expected cell's largest coordinate magnitude, or within
//! `overlay_tolerance::snap_order_vertex_within` for a snap-order cell),
//! and an area within 1e-9 relative. An aggregate union's cell may instead
//! match as a region (`backends/cuda/contracts/region-union.md`,
//! "Aggregate union regions"): the same type and part count, parts paired
//! with equal ring directions and boxes within h, every boundary point within
//! h of the other's boundary, and a symmetric difference of area at most 2 h P.

use crate::overlay_tolerance;
use std::cmp::Ordering;

/// A little- or big-endian WKB reader.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    little: bool,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let out = self.bytes.get(self.at..self.at + N)?.try_into().ok()?;
        self.at += N;
        Some(out)
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.take::<4>()?;
        Some(if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }
    fn f64(&mut self) -> Option<f64> {
        let b = self.take::<8>()?;
        Some(if self.little {
            f64::from_le_bytes(b)
        } else {
            f64::from_be_bytes(b)
        })
    }
    fn header(&mut self) -> Option<u32> {
        self.little = self.take::<1>()?[0] == 1;
        self.u32()
    }
}

type Ring = Vec<(f64, f64)>;

fn total(a: &(f64, f64), b: &(f64, f64)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

fn rings_order(a: &Ring, b: &Ring) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(p, q)| total(p, q))
        .find(|o| o.is_ne())
        .unwrap_or_else(|| a.len().cmp(&b.len()))
}

/// The polygon's rings, each open and rotated to start at its least
/// vertex (orientation kept), holes sorted after the shell.
fn polygon(reader: &mut Reader) -> Option<Vec<Ring>> {
    let rings = reader.u32()?;
    let mut out = Vec::new();
    for _ in 0..rings {
        let points = reader.u32()? as usize;
        let mut ring: Ring = (0..points)
            .map(|_| Some((reader.f64()?, reader.f64()?)))
            .collect::<Option<_>>()?;
        if ring.len() > 1 && ring.first() == ring.last() {
            ring.pop();
        }
        if let Some(least) = (0..ring.len()).min_by(|&i, &j| total(&ring[i], &ring[j])) {
            ring.rotate_left(least);
        }
        out.push(ring);
    }
    if out.len() > 1 {
        out[1..].sort_by(rings_order);
    }
    Some(out)
}

/// A normalized part: its type (1 Point, 2 LineString, 3 Polygon) and
/// rings (a Point's one ring of one point, a LineString's one ring of its
/// points in order; none when EMPTY).
type Part = (u32, Vec<Ring>);

fn part_order(a: &Part, b: &Part) -> Ordering {
    a.0.cmp(&b.0).then_with(|| {
        a.1.iter()
            .zip(&b.1)
            .map(|(p, q)| rings_order(p, q))
            .find(|o| o.is_ne())
            .unwrap_or_else(|| a.1.len().cmp(&b.1.len()))
    })
}

fn points(reader: &mut Reader, count: usize) -> Option<Ring> {
    (0..count)
        .map(|_| Some((reader.f64()?, reader.f64()?)))
        .collect()
}

/// One XY Point, LineString or Polygon of type `kind`, normalized.
fn part(reader: &mut Reader, kind: u32) -> Option<Part> {
    let rings = match kind {
        1 => {
            let p = points(reader, 1)?;
            if p[0].0.is_nan() && p[0].1.is_nan() {
                Vec::new()
            } else {
                vec![p]
            }
        }
        2 => {
            let count = reader.u32()? as usize;
            let line = points(reader, count)?;
            if line.is_empty() {
                Vec::new()
            } else {
                vec![line]
            }
        }
        3 => polygon(reader)?,
        _ => return None,
    };
    Some((kind, rings))
}

/// The normalized type and parts of an XY Point, LineString, Polygon, Multi*
/// or GeometryCollection EWKB hex cell (a collection's members sorted, so
/// part order and point order do not count), or None for anything
/// else.
fn normalized(hex: &str) -> Option<(u32, Vec<Part>)> {
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    let mut reader = Reader {
        bytes: &bytes,
        at: 0,
        little: true,
    };
    let kind = reader.header()?;
    let parts = match kind {
        1..=3 => vec![part(&mut reader, kind)?],
        4..=7 => {
            let count = reader.u32()?;
            let mut parts = Vec::new();
            for _ in 0..count {
                let member = reader.header()?;
                (kind == 7 || member == kind - 3).then_some(())?;
                parts.push(part(&mut reader, member)?);
            }
            parts.sort_by(part_order);
            parts
        }
        _ => return None,
    };
    (reader.at == bytes.len()).then_some((kind, parts))
}

/// Whether two normalized cells have the same type, parts, rings and vertex
/// counts, each vertex `within` the tolerance at the expected cell's scale.
/// With `rotate`, a polygon ring may start at any of its vertices: a
/// snap-order ring's least vertex can be another copy than the reference's.
fn same_geometry(
    actual: &(u32, Vec<Part>),
    expected: &(u32, Vec<Part>),
    within: fn((f64, f64), (f64, f64), f64) -> bool,
    rotate: bool,
) -> bool {
    let shape = |g: &(u32, Vec<Part>)| {
        g.1.iter()
            .map(|part| (part.0, part.1.iter().map(Vec::len).collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    let scale = expected
        .1
        .iter()
        .flat_map(|part| part.1.iter().flatten())
        .fold(0.0_f64, |s, p| s.max(p.0.abs()).max(p.1.abs()));
    let ring_matches = |kind: u32, a: &Ring, e: &Ring| {
        let starts = if rotate && kind == 3 {
            a.len().max(1)
        } else {
            1
        };
        (0..starts).any(|k| (0..e.len()).all(|i| within(a[(i + k) % a.len()], e[i], scale)))
    };
    actual.0 == expected.0
        && shape(actual) == shape(expected)
        && actual.1.iter().zip(&expected.1).all(|(a, e)| {
            a.1.iter()
                .zip(&e.1)
                .all(|(ring_a, ring_e)| ring_matches(a.0, ring_a, ring_e))
        })
}

/// The binary64 epsilons times S within which an aggregate union's boundary
/// lies from the reference's: h in region-union.md, "Aggregate union regions".
pub const UNION_REGION_EPSILONS: f64 = 256.0;

/// The ring's edges, closing edge included.
fn edges(ring: &Ring) -> impl Iterator<Item = ((f64, f64), (f64, f64))> + '_ {
    (0..ring.len()).map(|i| (ring[i], ring[(i + 1) % ring.len()]))
}

/// Twice the ring's signed area, positive counterclockwise, from offsets to
/// its first vertex so that coordinates far from the origin do not cancel it.
fn twice_area(ring: &Ring) -> f64 {
    let o = ring[0];
    edges(ring)
        .map(|(p, q)| (p.0 - o.0) * (q.1 - o.1) - (q.0 - o.0) * (p.1 - o.1))
        .sum()
}

fn segment_distance(p: (f64, f64), (a, b): ((f64, f64), (f64, f64))) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = dx * dx + dy * dy;
    let t = if length > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy)
}

type Edge = ((f64, f64), (f64, f64));

/// The parameters `t` in [0, 1] at which `p + t (q - p)` lies within `h` of
/// segment `ab`: the edge's intersection with that segment's h-capsule, an
/// interval, empty when its low end exceeds its high end.
fn capsule_interval((p, q): Edge, (a, b): Edge, h: f64) -> (f64, f64) {
    let d = (q.0 - p.0, q.1 - p.1);
    let dd = d.0 * d.0 + d.1 * d.1;
    if dd == 0.0 {
        return if segment_distance(p, (a, b)) <= h {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        };
    }
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in [a, b] {
        let o = (p.0 - c.0, p.1 - c.1);
        let t0 = -(o.0 * d.0 + o.1 * d.1) / dd;
        let near = (o.0 + t0 * d.0, o.1 + t0 * d.1);
        let rest = h * h - (near.0 * near.0 + near.1 * near.1);
        if rest >= 0.0 {
            let half = rest.sqrt() / dd.sqrt();
            low = low.min(t0 - half);
            high = high.max(t0 + half);
        }
    }
    let e = (b.0 - a.0, b.1 - a.1);
    let length = e.0.hypot(e.1);
    if length > 0.0 {
        let (u, o) = ((e.0 / length, e.1 / length), (p.0 - a.0, p.1 - a.1));
        let solve = |value: f64, slope: f64, lo: f64, hi: f64| {
            if slope == 0.0 {
                if (lo..=hi).contains(&value) {
                    (f64::NEG_INFINITY, f64::INFINITY)
                } else {
                    (f64::INFINITY, f64::NEG_INFINITY)
                }
            } else {
                let (x, y) = ((lo - value) / slope, (hi - value) / slope);
                (x.min(y), x.max(y))
            }
        };
        let across = solve(u.0 * o.1 - u.1 * o.0, u.0 * d.1 - u.1 * d.0, -h, h);
        let along = solve(u.0 * o.0 + u.1 * o.1, u.0 * d.0 + u.1 * d.1, 0.0, length);
        let (lo, hi) = (across.0.max(along.0), across.1.min(along.1));
        if lo <= hi {
            low = low.min(lo);
            high = high.max(hi);
        }
    }
    (low.max(0.0), high.min(1.0))
}

/// Whether every point of `rings`' edges, not only their vertices, lies
/// within `h` of `other`'s: each edge is covered by its capsule intervals.
fn boundary_within(rings: &[&Ring], other: &[&Ring], h: f64) -> bool {
    rings.iter().flat_map(|ring| edges(ring)).all(|edge| {
        let mut intervals: Vec<_> = other
            .iter()
            .flat_map(|ring| edges(ring))
            .map(|segment| capsule_interval(edge, segment, h))
            .filter(|(low, high)| low <= high)
            .collect();
        intervals.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut reach = 0.0;
        for (low, high) in intervals {
            if low > reach {
                return false;
            }
            reach = f64::max(reach, high);
        }
        reach >= 1.0
    })
}

/// The even-odd area of `rings` taken together: for two valid polygons'
/// rings, the area of their symmetric difference. Slabs between every vertex
/// and crossing height hold edges that do not cross, paired left to right.
fn even_odd_area(rings: &[&Ring]) -> f64 {
    let all: Vec<_> = rings
        .iter()
        .flat_map(|ring| edges(ring))
        .filter(|(p, q)| p.1 != q.1)
        .collect();
    let mut heights: Vec<f64> = all.iter().flat_map(|(p, q)| [p.1, q.1]).collect();
    for (i, &(a, b)) in all.iter().enumerate() {
        for &(c, d) in &all[i + 1..] {
            let denominator = (b.0 - a.0) * (d.1 - c.1) - (b.1 - a.1) * (d.0 - c.0);
            if denominator != 0.0 {
                let t = ((c.0 - a.0) * (d.1 - c.1) - (c.1 - a.1) * (d.0 - c.0)) / denominator;
                let u = ((c.0 - a.0) * (b.1 - a.1) - (c.1 - a.1) * (b.0 - a.0)) / denominator;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    heights.push(a.1 + t * (b.1 - a.1));
                }
            }
        }
    }
    heights.sort_by(f64::total_cmp);
    heights.dedup();
    let mut area = 0.0;
    for slab in heights.windows(2) {
        let (low, high) = (slab[0], slab[1]);
        let x =
            |(p, q): ((f64, f64), (f64, f64)), y: f64| p.0 + (y - p.1) * (q.0 - p.0) / (q.1 - p.1);
        let mut crossing: Vec<(f64, f64, f64)> = all
            .iter()
            .filter(|(p, q)| p.1.min(q.1) <= low && p.1.max(q.1) >= high)
            .map(|&edge| (x(edge, (low + high) / 2.0), x(edge, low), x(edge, high)))
            .collect();
        if crossing.len() % 2 == 1 {
            return f64::NAN;
        }
        crossing.sort_by(|a, b| a.0.total_cmp(&b.0));
        area += crossing
            .chunks(2)
            .map(|pair| (pair[1].1 + pair[1].2 - pair[0].1 - pair[0].2) / 2.0 * (high - low))
            .sum::<f64>();
    }
    area
}

/// Whether `edges[i]` lists the right items left item i may take, so that
/// every left item takes a distinct one.
fn bijection(edges: &[Vec<usize>]) -> bool {
    fn assign(
        i: usize,
        edges: &[Vec<usize>],
        seen: &mut [bool],
        taken: &mut [Option<usize>],
    ) -> bool {
        for &j in &edges[i] {
            if !seen[j] {
                seen[j] = true;
                if taken[j].is_none_or(|k| assign(k, edges, seen, taken)) {
                    taken[j] = Some(i);
                    return true;
                }
            }
        }
        false
    }
    let mut taken = vec![None; edges.len()];
    (0..edges.len()).all(|i| assign(i, edges, &mut vec![false; edges.len()], &mut taken))
}

/// Whether two normalized polygonal cells match as regions under
/// region-union.md "Aggregate union regions", h the expected cell's
/// `UNION_REGION_EPSILONS` eps x S.
fn same_region(actual: &(u32, Vec<Part>), expected: &(u32, Vec<Part>)) -> bool {
    let polygonal =
        |g: &(u32, Vec<Part>)| matches!(g.0, 3 | 6) && g.1.iter().all(|part| part.0 == 3);
    if actual.0 != expected.0
        || actual.1.len() != expected.1.len()
        || !polygonal(actual)
        || !polygonal(expected)
    {
        return false;
    }
    fn rings(g: &(u32, Vec<Part>)) -> Vec<&Ring> {
        g.1.iter().flat_map(|part| &part.1).collect()
    }
    let (observed, wanted) = (rings(actual), rings(expected));
    if actual
        .1
        .iter()
        .chain(&expected.1)
        .any(|part| part.1.is_empty())
        || observed.iter().chain(&wanted).any(|ring| ring.len() < 3)
    {
        return actual == expected;
    }
    let scale = wanted
        .iter()
        .flat_map(|ring| ring.iter())
        .fold(0.0_f64, |s, p| s.max(p.0.abs()).max(p.1.abs()));
    let h = UNION_REGION_EPSILONS * f64::EPSILON * scale;
    let signature = |part: &Part| {
        let mut holes: Vec<bool> = part.1[1..]
            .iter()
            .map(|ring| twice_area(ring) > 0.0)
            .collect();
        holes.sort();
        let points = || part.1[0].iter();
        let bounds = [
            points().map(|p| p.0).fold(f64::INFINITY, f64::min),
            points().map(|p| p.1).fold(f64::INFINITY, f64::min),
            points().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max),
            points().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max),
        ];
        ((twice_area(&part.1[0]) > 0.0, holes), bounds)
    };
    let pairs: Vec<Vec<usize>> = expected
        .1
        .iter()
        .map(|e| {
            let (directions, bounds) = signature(e);
            (0..actual.1.len())
                .filter(|&i| {
                    let (other, near) = signature(&actual.1[i]);
                    other == directions && near.iter().zip(bounds).all(|(a, b)| (a - b).abs() <= h)
                })
                .collect()
        })
        .collect();
    let length: f64 = wanted
        .iter()
        .flat_map(|ring| edges(ring))
        .map(|(p, q)| (q.0 - p.0).hypot(q.1 - p.1))
        .sum();
    bijection(&pairs)
        && boundary_within(&observed, &wanted, h)
        && boundary_within(&wanted, &observed, h)
        && even_odd_area(&[observed.as_slice(), wanted.as_slice()].concat()) <= 2.0 * h * length
}

/// Whether one TSV cell matches its expected text under its column kind:
/// `b'a'` an area, `b'g'` an EWKB hex geometry, `b's'` an EWKB hex geometry
/// of a snap-order record, `b'u'` an aggregate union's EWKB hex geometry
/// (the vertex rule, else `same_region`), anything else exact text.
pub fn same_cell(actual: &str, expected: &str, kind: u8) -> bool {
    if actual == expected {
        return true;
    }
    match kind {
        b'a' => match (actual.parse::<f64>(), expected.parse::<f64>()) {
            (Ok(a), Ok(e)) if a.is_finite() && e.is_finite() => {
                (a - e).abs() <= 1e-9 * a.abs().max(e.abs())
            }
            _ => false,
        },
        b'g' | b's' | b'u' => match (normalized(actual), normalized(expected)) {
            (Some(a), Some(e)) if kind == b'g' => {
                same_geometry(&a, &e, overlay_tolerance::vertex_within, false)
            }
            (Some(a), Some(e)) if kind == b'u' => {
                same_geometry(&a, &e, overlay_tolerance::vertex_within, false)
                    || same_region(&a, &e)
            }
            (Some(a), Some(e)) => {
                same_geometry(&a, &e, overlay_tolerance::snap_order_vertex_within, true)
            }
            _ => false,
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{even_odd_area, same_cell, UNION_REGION_EPSILONS};

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().fold(String::new(), |mut hex, b| {
            hex.push_str(&format!("{b:02X}"));
            hex
        })
    }

    /// The little-endian WKB of a Polygon of the open `rings`, each closed.
    fn polygon(rings: &[Vec<(f64, f64)>]) -> Vec<u8> {
        let mut bytes = vec![1u8];
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((rings.len() as u32).to_le_bytes());
        for ring in rings {
            bytes.extend((ring.len() as u32 + 1).to_le_bytes());
            for (x, y) in ring.iter().chain(&ring[..1]) {
                bytes.extend(x.to_le_bytes());
                bytes.extend(y.to_le_bytes());
            }
        }
        bytes
    }

    /// The little-endian WKB hex of a MultiPolygon of `parts`.
    fn multipolygon(parts: &[Vec<Vec<(f64, f64)>>]) -> String {
        let mut bytes = vec![1u8];
        bytes.extend(6u32.to_le_bytes());
        bytes.extend((parts.len() as u32).to_le_bytes());
        for rings in parts {
            bytes.extend(polygon(rings));
        }
        hex(&bytes)
    }

    /// The little-endian WKB hex of the closed triangle `points`.
    fn triangle(points: [(f64, f64); 3]) -> String {
        hex(&polygon(&[points.to_vec()]))
    }

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<(f64, f64)> {
        vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    }

    #[test]
    fn even_odd_area_of_two_rings_is_their_symmetric_difference() {
        let (a, b) = (square(0.0, 0.0, 4.0, 4.0), square(2.0, 1.0, 6.0, 5.0));
        assert_eq!(even_odd_area(&[&a, &b]), 20.0);
        assert_eq!(even_odd_area(&[&a, &square(1.0, 1.0, 2.0, 2.0)]), 15.0);
        assert_eq!(even_odd_area(&[&a, &a]), 0.0);
    }

    #[test]
    fn union_cells_compare_whole_boundary_segments() {
        // Every vertex of either notch lies within h of the square's boundary;
        // the notch walls run 5 units inside it.
        let h = UNION_REGION_EPSILONS * f64::EPSILON * 10.0;
        let square: Vec<_> = square(0.0, 0.0, 10.0, 10.0).into_iter().rev().collect();
        assert_eq!(square[..2], [(0.0, 10.0), (10.0, 10.0)]);
        let expected = hex(&polygon(&[square.clone()]));
        for width in [h / 2.0, 16.0 * h] {
            let mut notched = square.clone();
            notched.splice(
                1..1,
                [
                    (5.0, 10.0),
                    (5.0, h / 2.0),
                    (5.0 + width, h / 2.0),
                    (5.0 + width, 10.0),
                ],
            );
            assert_eq!(
                even_odd_area(&[&notched, &square]) > 2.0 * h * 40.0,
                width > h,
                "only the wider notch exceeds the area budget"
            );
            let actual = hex(&polygon(&[notched]));
            assert!(!same_cell(&actual, &expected, b'u'), "{width}");
            assert!(!same_cell(&expected, &actual, b'u'), "{width}");
        }
    }

    #[test]
    fn union_cells_fail_on_area_where_every_boundary_point_is_near() {
        // A hole h/4 inside the shell against a small hole at its corner:
        // every point of either boundary lies within h of the other's.
        let outer: Vec<_> = square(0.0, 0.0, 10.0, 10.0).into_iter().rev().collect();
        let other: Vec<_> = square(20.0, 20.0, 30.0, 30.0).into_iter().rev().collect();
        for extra in [false, true] {
            let d = UNION_REGION_EPSILONS * f64::EPSILON * if extra { 30.0 } else { 10.0 } / 4.0;
            let region = |hole: Vec<(f64, f64)>| {
                let part = vec![outer.clone(), hole];
                if extra {
                    multipolygon(&[part, vec![other.clone()]])
                } else {
                    hex(&polygon(&part))
                }
            };
            let wide = region(square(d, d, 10.0 - d, 10.0 - d));
            let small = region(square(d, d, 2.0 * d, 2.0 * d));
            assert!(!same_cell(&small, &wide, b'u'), "extra part: {extra}");
            assert!(!same_cell(&wide, &small, b'u'), "extra part: {extra}");
        }
    }

    #[test]
    fn union_cells_read_ring_direction_far_from_the_origin() {
        let far = 1e8;
        let shell: Vec<_> = square(far, far, far + 1.0, far + 1.0)
            .into_iter()
            .rev()
            .collect();
        let hole = square(far + 0.25, far + 0.25, far + 0.5, far + 0.5);
        let expected = hex(&polygon(&[shell.clone(), hole.clone()]));
        assert!(same_cell(&expected, &expected, b'u'));
        let reversed = |ring: &[(f64, f64)]| ring.iter().rev().copied().collect::<Vec<_>>();
        for (label, wrong) in [
            ("reversed shell", polygon(&[reversed(&shell), hole.clone()])),
            ("reversed hole", polygon(&[shell.clone(), reversed(&hole)])),
        ] {
            assert!(!same_cell(&hex(&wrong), &expected, b'u'), "{label}");
        }
    }

    #[test]
    fn union_cells_match_as_regions() {
        let shell: Vec<_> = square(0.0, 0.0, 4.0, 4.0).into_iter().rev().collect();
        let hole = square(1.0, 1.0, 2.0, 2.0);
        let other: Vec<_> = square(10.0, 0.0, 14.0, 4.0).into_iter().rev().collect();
        let region = |shell: &[(f64, f64)]| {
            multipolygon(&[vec![shell.to_vec(), hole.clone()], vec![other.clone()]])
        };
        let expected = region(&shell);
        assert_eq!(shell[..2], [(0.0, 4.0), (4.0, 4.0)]);
        let h = UNION_REGION_EPSILONS * f64::EPSILON * 14.0;
        let mut collinear = shell.clone();
        collinear.insert(1, (2.0, 4.0 + 0.5 * h));
        let mut moved = shell.clone();
        moved.insert(1, (2.0, 4.0 + 2.0 * h));
        assert!(!same_cell(&region(&collinear), &expected, b'g'));
        assert!(same_cell(&region(&collinear), &expected, b'u'));
        assert!(same_cell(&expected, &region(&collinear), b'u'));
        let reordered = multipolygon(&[vec![other.clone()], vec![shell.clone(), hole.clone()]]);
        assert!(same_cell(&reordered, &expected, b'u'));
        let reversed: Vec<_> = shell.iter().rev().copied().collect();
        for (label, wrong) in [
            ("vertex moved off the boundary", region(&moved)),
            (
                "hole removed",
                multipolygon(&[vec![shell.clone()], vec![other.clone()]]),
            ),
            (
                "part removed",
                multipolygon(&[vec![shell.clone(), hole.clone()]]),
            ),
            ("shell reversed", region(&reversed)),
        ] {
            assert!(!same_cell(&wrong, &expected, b'u'), "{label}");
        }
    }

    const REFERENCE: [(f64, f64); 3] = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.75)];

    #[test]
    fn snap_order_cells_allow_a_copy_within_s_over_1e12() {
        let moved = triangle([(0.0, 0.0), (0.5 + 1.7e-15, 0.0), (0.0, 0.75)]);
        assert!(!same_cell(&moved, &triangle(REFERENCE), b'g'));
        assert!(same_cell(&moved, &triangle(REFERENCE), b's'));
        let far = triangle([(0.0, 0.0), (0.5 + 1e-12, 0.0), (0.0, 0.75)]);
        assert!(!same_cell(&far, &triangle(REFERENCE), b's'));
    }

    #[test]
    fn snap_order_cells_match_rings_whose_least_vertex_is_another_copy() {
        // (1e-15, 0) is not the least vertex, so the normalized rings
        // start at different vertices.
        let moved = triangle([(1e-15, 0.0), (0.5, 0.0), (0.0, 0.75)]);
        assert!(!same_cell(&moved, &triangle(REFERENCE), b'g'));
        assert!(same_cell(&moved, &triangle(REFERENCE), b's'));
        let far = triangle([(1e-12, 0.0), (0.5, 0.0), (0.0, 0.75)]);
        assert!(!same_cell(&far, &triangle(REFERENCE), b's'));
    }
}
