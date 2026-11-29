// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PROJ's choice of operation for each point, and the region of source
//! coordinates in which that choice is one operation.
//!
//! PROJ 9.4.0 (`pj_get_suggested_operation` in `4D_api.cpp`) keeps, for a
//! transformer created from a CRS pair with several candidates, one entry per
//! piece of each candidate's area of use, split at the antimeridian and
//! placed in the source CRS as the bounding box of 84 points along its edges.
//! For each point it takes the first instantiable entry whose box contains
//! the point, offshore or not, and replaces that pick by a later instantiable,
//! onshore entry that [`replaces`] it. A point in no box falls back to the
//! first operation that needs no grid.
//!
//! Boxes are closed and their edges are axis-parallel, so the pick is
//! constant on each cell of the arrangement of their edges. Resolution
//! evaluates it at every corner, every edge between corners, and every cell
//! centre of a region, which covers every point of the region.
//!
//! When PROJ picks more than one candidate over a region, [`RowChoice`]
//! carries PROJ's list to execution, which repeats PROJ's choice for each row.

use super::{AreaOfUse, AxisOrder, Candidate};
use crate::proj::crs::preparation::{heap_fields, Preparation};
use crate::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A closed box in the coordinates of a CRS, `x` and `y` in the CRS's own
/// axis order. An unbounded side holds `f64::MAX` or `-f64::MAX`, as in PROJ.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrsBox {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl CrsBox {
    pub(crate) const UNBOUNDED: Self = Self {
        min_x: -f64::MAX,
        min_y: -f64::MAX,
        max_x: f64::MAX,
        max_y: f64::MAX,
    };

    pub fn contains(&self, x: f64, y: f64) -> bool {
        self.min_x <= x && x <= self.max_x && self.min_y <= y && y <= self.max_y
    }

    fn intersection(&self, other: &Self) -> Option<Self> {
        let meet = Self {
            min_x: self.min_x.max(other.min_x),
            min_y: self.min_y.max(other.min_y),
            max_x: self.max_x.min(other.max_x),
            max_y: self.max_y.min(other.max_y),
        };
        (meet.min_x <= meet.max_x && meet.min_y <= meet.max_y).then_some(meet)
    }

    fn swapped(&self) -> Self {
        Self {
            min_x: self.min_y,
            min_y: self.min_x,
            max_x: self.max_y,
            max_y: self.max_x,
        }
    }

    fn axis(&self, axis: usize) -> (f64, f64) {
        if axis == 0 {
            (self.min_x, self.max_x)
        } else {
            (self.min_y, self.max_y)
        }
    }

    fn with_axis(mut self, axis: usize, (low, high): (f64, f64)) -> Option<Self> {
        if axis == 0 {
            self.min_x = self.min_x.max(low);
            self.max_x = self.max_x.min(high);
        } else {
            self.min_y = self.min_y.max(low);
            self.max_y = self.max_y.min(high);
        }
        (self.min_x <= self.max_x && self.min_y <= self.max_y).then_some(self)
    }
}

/// A geographic box in degrees, `[west, south, east, north]`, split at the
/// antimeridian as PROJ splits an area of use.
pub(crate) fn split(
    west: f64,
    south: f64,
    east: f64,
    north: f64,
) -> impl Iterator<Item = [f64; 4]> {
    if west <= east {
        [Some([west, south, east, north]), None]
    } else {
        [
            Some([west, south, 180.0, north]),
            Some([-180.0, south, east, north]),
        ]
    }
    .into_iter()
    .flatten()
}

/// PROJ's pseudo-area of a piece: the integral of cos(latitude) over it, in
/// PROJ's arithmetic.
pub(crate) fn pseudo_area([west, south, east, north]: [f64; 4]) -> f64 {
    let radians = |degrees: f64| degrees / 180.0 * std::f64::consts::PI;
    let (w, s, mut e, n) = (radians(west), radians(south), radians(east), radians(north));
    if w > e {
        e += 2.0 * std::f64::consts::PI;
    }
    (e - w) * (n.sin() - s.sin())
}

/// One entry of PROJ's per-point list: a piece of a candidate's area of use
/// and its box in the source CRS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AreaPiece {
    pub pseudo_area: f64,
    pub source: CrsBox,
}

/// PROJ's `normalizeLongitude` in `pj_get_suggested_operation`.
pub fn normalize_longitude(mut x: f64) -> f64 {
    if x > 180.0 {
        x -= 360.0;
        if x > 180.0 {
            x = (x + 180.0) % 360.0 - 180.0;
        }
    } else if x < -180.0 {
        x += 360.0;
        if x < -180.0 {
            x = (x + 180.0) % 360.0 - 180.0;
        }
    }
    x
}

/// The rows that the selected operation serves: the source coordinates where
/// creation evaluated PROJ's per-point choice and found the selected
/// operation. Rows elsewhere fail with `OUT_OF_DOMAIN`, cause
/// `OUTSIDE_IMPLEMENTATION_LIMITS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PickRegion {
    /// Closed boxes in the source CRS, in the axis order of the rows.
    pub boxes: Vec<CrsBox>,
    /// The row axis that holds longitude in degrees, when the source CRS is
    /// geographic in degrees.
    pub longitude_axis: Option<usize>,
    /// Whether a row is tested at its longitude normalized as PROJ
    /// normalizes it. PROJ takes an entry whose box holds the row or the row
    /// at its normalized longitude, so its choice at a row is its choice at
    /// the normalized longitude when every usable box lies within
    /// [-180, 180] or spans every longitude. A normalized longitude that stays
    /// outside [-180, 180] lies only in the boxes that span every longitude,
    /// and the region's samples beyond that range evaluate exactly those.
    pub normalizes_longitude: bool,
}

impl PickRegion {
    pub fn contains(&self, x: f64, y: f64) -> bool {
        let (x, y) = match (self.normalizes_longitude, self.longitude_axis) {
            (true, Some(0)) => (normalize_longitude(x), y),
            (true, Some(_)) => (x, normalize_longitude(y)),
            _ => (x, y),
        };
        self.boxes.iter().any(|bounds| bounds.contains(x, y))
    }

    /// The region for rows whose first two ordinates are swapped.
    pub(crate) fn swapped(&self, budget: &Preparation) -> Result<Self> {
        Ok(Self {
            boxes: budget.collect(self.boxes.iter().map(CrsBox::swapped))?,
            longitude_axis: self.longitude_axis.map(|axis| 1 - axis),
            normalizes_longitude: self.normalizes_longitude,
        })
    }
}

fn usable(candidate: &Candidate) -> bool {
    candidate.instantiable && candidate.grids.iter().all(|grid| grid.available)
}

fn offshore(candidate: &Candidate) -> bool {
    candidate
        .area_of_use
        .as_ref()
        .is_some_and(AreaOfUse::offshore)
}

/// PROJ's choice over the region where `selected` applies, narrowed by
/// `interest` (boxes in the source CRS), and that region.
///
/// The region holds the selected candidate's boxes intersected with
/// `interest`, or `interest` itself when `selected` is `None`. Where rows are
/// not normalized, it is clipped to [-180, 180] on `longitude_axis`, since
/// PROJ tests a row beyond that range at its normalized longitude too. The
/// picks are PROJ's choice at every point of the region in candidate order;
/// `None` stands for a point that no usable candidate contains.
pub(crate) fn per_point_picks(
    candidates: &[Candidate],
    selected: Option<usize>,
    interest: &[CrsBox],
    longitude_axis: Option<usize>,
    budget: &Preparation,
) -> Result<(BTreeSet<Option<usize>>, PickRegion)> {
    budget.scoped(|| {
        let entries: Vec<(usize, AreaPiece)> = budget.collect(
            candidates
                .iter()
                .enumerate()
                .flat_map(|(index, candidate)| {
                    candidate.pieces.iter().map(move |piece| (index, *piece))
                }),
        )?;
        let normalizes_longitude = longitude_axis.is_some_and(|axis| {
            entries
                .iter()
                .filter(|(index, _)| usable(&candidates[*index]))
                .all(|(_, piece)| {
                    let (low, high) = piece.source.axis(axis);
                    (-180.0 <= low && high <= 180.0) || (low == -f64::MAX && high == f64::MAX)
                })
        });
        let within: Vec<CrsBox> = match selected {
            Some(selected) => {
                budget.collect(candidates[selected].pieces.iter().flat_map(|piece| {
                    interest
                        .iter()
                        .filter_map(move |area| piece.source.intersection(area))
                }))?
            }
            None => budget.to_vec(interest)?,
        };
        let boxes: Vec<CrsBox> =
            budget.collect(
                within
                    .iter()
                    .copied()
                    .filter_map(|region| match longitude_axis {
                        Some(axis) if !normalizes_longitude => {
                            region.with_axis(axis, (-180.0, 180.0))
                        }
                        _ => Some(region),
                    }),
            )?;
        budget.discard(within)?;
        let mut picks = BTreeSet::new();
        for region in &boxes {
            let xs = samples(
                region.min_x,
                region.max_x,
                entries
                    .iter()
                    .flat_map(|(_, piece)| [piece.source.min_x, piece.source.max_x]),
                budget,
            )?;
            let ys = samples(
                region.min_y,
                region.max_y,
                entries
                    .iter()
                    .flat_map(|(_, piece)| [piece.source.min_y, piece.source.max_y]),
                budget,
            )?;
            for &x in &xs {
                for &y in &ys {
                    budget.set_insert(&mut picks, pick(candidates, &entries, x, y))?;
                }
            }
            budget.discard(xs)?;
            budget.discard(ys)?;
        }
        Ok((
            picks,
            PickRegion {
                boxes,
                longitude_axis,
                normalizes_longitude,
            },
        ))
    })
}

/// The bounds, the edges strictly between them, and the midpoints of the
/// intervals they form. Halving each end keeps the midpoint of an unbounded
/// interval finite.
fn samples(
    low: f64,
    high: f64,
    edges: impl Iterator<Item = f64>,
    budget: &Preparation,
) -> Result<Vec<f64>> {
    let mut cuts: Vec<f64> = budget.collect(
        std::iter::once(low)
            .chain(edges.filter(|edge| low < *edge && *edge < high))
            .chain(std::iter::once(high)),
    )?;
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let intervals = cuts.len().saturating_sub(1);
    for index in 0..intervals {
        let middle = cuts[index] / 2.0 + cuts[index + 1] / 2.0;
        budget.push(&mut cuts, middle)?;
    }
    Ok(cuts)
}

/// PROJ's pick at one point of the source CRS, or `None` when no usable
/// candidate contains it.
fn pick(candidates: &[Candidate], entries: &[(usize, AreaPiece)], x: f64, y: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &(index, piece) in entries {
        if !piece.source.contains(x, y) {
            continue;
        }
        let candidate = &candidates[index];
        let takes = best.is_none_or(|(current, area)| {
            replaces(candidate, piece.pseudo_area, &candidates[current], area)
                && !offshore(candidate)
        });
        if takes && usable(candidate) {
            best = Some((index, piece.pseudo_area));
        }
    }
    best.map(|(index, _)| index)
}

/// PROJ's accuracy and area test for replacing the current pick `best` by
/// `alternative` at a point both contain. PROJ also requires the alternative
/// to be onshore.
pub(crate) fn replaces(
    alternative: &Candidate,
    area: f64,
    best: &Candidate,
    best_area: f64,
) -> bool {
    proj_replaces(
        proj_accuracy(alternative.accuracy_metres),
        area,
        unknown_area_name(alternative),
        proj_accuracy(best.accuracy_metres),
        best_area,
        unknown_area_name(best),
        priority_operation(&best.name),
    )
}

/// PROJ's accuracy of an operation: -1 when it reports none.
fn proj_accuracy(accuracy_metres: Option<f64>) -> f64 {
    accuracy_metres.unwrap_or(-1.0)
}

/// The replacement test of `pj_get_suggested_operation` on PROJ's own
/// values. A known accuracy is never negative, so an unknown one replaces or
/// yields to a known one only through equality, which never holds.
#[allow(clippy::too_many_arguments)]
fn proj_replaces(
    accuracy: f64,
    area: f64,
    unknown_area: bool,
    best_accuracy: f64,
    best_area: f64,
    best_unknown_area: bool,
    best_priority: bool,
) -> bool {
    (accuracy >= 0.0 && accuracy < best_accuracy)
        || (accuracy == best_accuracy
            && area < best_area
            && (best_unknown_area || !unknown_area)
            && !best_priority)
}

fn unknown_area_name(candidate: &Candidate) -> bool {
    candidate
        .area_of_use
        .as_ref()
        .is_none_or(|area| area.name.is_empty() || area.name == "unknown")
}

/// Operations PROJ keeps for a point against a smaller area of equal
/// accuracy: the NADCON5 NAD83 to NAD83(HARN) grids and the null
/// GDA94 and GDA2020 to WGS 84 transformations.
fn priority_operation(name: &str) -> bool {
    [
        "NAD83 to NAD83(HARN) (47)",
        "NAD83 to NAD83(HARN) (48)",
        "NAD83 to NAD83(HARN) (49)",
        "NAD83 to NAD83(HARN) (50)",
        "GDA94 to WGS 84 (1)",
        "GDA2020 to WGS 84 (2)",
    ]
    .iter()
    .any(|operation| name.contains(operation))
}

/// One usable entry of PROJ's per-point list, as execution evaluates it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChoiceEntry {
    /// The entry's candidate, as an index into [`RowChoice::candidates`].
    /// `None` for a candidate that PROJ never picks inside the served rows.
    pub candidate: Option<usize>,
    pub rank: usize,
    /// The entry's box in the source CRS, in the CRS's own axis order.
    pub native: CrsBox,
    /// The same box with longitude or easting first.
    pub always_xy: CrsBox,
    pub pseudo_area: f64,
    /// PROJ's accuracy in metres, -1 when PROJ reports none.
    pub accuracy: f64,
    pub offshore: bool,
    pub unknown_area_name: bool,
    pub priority: bool,
}

/// PROJ's per-point choice among several candidates, carried to execution.
///
/// `proj_trans` on a transformer with several candidates walks its list in
/// order (`pj_get_suggested_operation` and `proj_trans`, in `src/4D_api.cpp`
/// of PROJ 9.4.0 and `src/trans.cpp` of PROJ 9.8.1). An entry holds a point when its closed box in the source CRS
/// holds the point, or, for a source CRS in degrees of longitude, when the box
/// holds the point at its normalized longitude. The first entry that holds the
/// point is the pick; a later entry replaces it when it is onshore and either
/// more accurate, or equally accurate with a smaller pseudo-area, unless the
/// later area is unnamed and the current one is named, or the current pick is
/// a priority operation. Entries whose candidate is not instantiable are
/// skipped. A point that no entry holds runs PROJ's last resort, the first
/// candidate in its list that uses no grid, or fails when there is none.
///
/// PROJ retries a point whose picked operation fails: twice with the pick
/// among the entries of the operations not yet tried, then with the last
/// resort, whose outcome it returns. Execution runs the first pick only,
/// because cugeo-proj fails rows outside a projection profile's domain that
/// PROJ transforms, and a retry would then return another operation's
/// coordinate. A row the first pick fails with PROJ's own rejection keeps
/// that cause only when every operation PROJ's retry tries is prepared here
/// and rejects the row too; otherwise its cause is
/// `OUTSIDE_IMPLEMENTATION_LIMITS` (host and CUDA execution both evaluate
/// the retry, to classify the row only).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RowChoice {
    /// The candidates that rows execute, in PROJ's ranking: each one PROJ
    /// picks at some point of the served rows, and the fallback when a row
    /// can run it.
    pub candidates: Vec<Candidate>,
    /// PROJ's list of usable entries, in its order.
    pub entries: Vec<ChoiceEntry>,
    /// PROJ's last resort when it is one of `candidates`: the candidate a row
    /// that no entry holds runs, and the last operation PROJ's retry runs.
    pub fallback: Option<usize>,
    /// The row axis that holds longitude in degrees, in each axis order.
    pub native_longitude_axis: Option<usize>,
    pub always_xy_longitude_axis: Option<usize>,
}

/// One entry of [`OrderedChoice`], with its box in the rows' axis order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OrderedEntry {
    pub candidate: Option<usize>,
    pub bounds: CrsBox,
    pub pseudo_area: f64,
    pub accuracy: f64,
    pub offshore: bool,
    pub unknown_area_name: bool,
    pub priority: bool,
}

/// A [`RowChoice`] in one row axis order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OrderedChoice {
    pub entries: Vec<OrderedEntry>,
    pub fallback: Option<usize>,
    pub longitude_axis: Option<usize>,
}

heap_fields!(CrsBox =>);
heap_fields!(AreaPiece =>);
heap_fields!(ChoiceEntry =>);
heap_fields!(OrderedEntry =>);
heap_fields!(PickRegion => boxes);
heap_fields!(RowChoice => candidates, entries);
heap_fields!(OrderedChoice => entries);

impl RowChoice {
    pub fn ordered(&self, axis_order: AxisOrder) -> OrderedChoice {
        self.with_entries(axis_order, self.ordered_entries(axis_order).collect())
    }

    pub(crate) fn ordered_in(
        &self,
        axis_order: AxisOrder,
        budget: &Preparation,
    ) -> Result<OrderedChoice> {
        Ok(self.with_entries(
            axis_order,
            budget.collect(self.ordered_entries(axis_order))?,
        ))
    }

    fn ordered_entries(
        &self,
        axis_order: AxisOrder,
    ) -> impl ExactSizeIterator<Item = OrderedEntry> + '_ {
        self.entries.iter().map(move |entry| OrderedEntry {
            candidate: entry.candidate,
            bounds: match axis_order {
                AxisOrder::Native => entry.native,
                AxisOrder::AlwaysXy => entry.always_xy,
            },
            pseudo_area: entry.pseudo_area,
            accuracy: entry.accuracy,
            offshore: entry.offshore,
            unknown_area_name: entry.unknown_area_name,
            priority: entry.priority,
        })
    }

    fn with_entries(&self, axis_order: AxisOrder, entries: Vec<OrderedEntry>) -> OrderedChoice {
        OrderedChoice {
            entries,
            fallback: self.fallback,
            longitude_axis: match axis_order {
                AxisOrder::Native => self.native_longitude_axis,
                AxisOrder::AlwaysXy => self.always_xy_longitude_axis,
            },
        }
    }
}

impl OrderedChoice {
    /// The candidate PROJ runs for the row `(x, y)`, or `None` when PROJ
    /// picks a candidate outside [`RowChoice::candidates`] or has no
    /// operation for the row.
    pub fn choose(&self, x: f64, y: f64) -> Option<usize> {
        self.pick(x, y).map(|(candidate, _)| candidate)
    }

    /// [`Self::choose`]'s candidate and whether an entry picked it, rather
    /// than the fallback.
    pub fn pick(&self, x: f64, y: f64) -> Option<(usize, bool)> {
        match self.best(x, y, &[]) {
            Some(entry) => entry.candidate.map(|candidate| (candidate, true)),
            None => self.fallback.map(|candidate| (candidate, false)),
        }
    }

    /// PROJ's pick among the entries that hold `(x, y)`, skipping the entries
    /// of the `excluded` candidates as PROJ's retry skips the operations it
    /// tried.
    pub(crate) fn best(&self, x: f64, y: f64, excluded: &[usize]) -> Option<&OrderedEntry> {
        let mut best: Option<&OrderedEntry> = None;
        for entry in &self.entries {
            if !self.holds(&entry.bounds, x, y)
                || entry
                    .candidate
                    .is_some_and(|candidate| excluded.contains(&candidate))
            {
                continue;
            }
            let takes = best.is_none_or(|current| {
                proj_replaces(
                    entry.accuracy,
                    entry.pseudo_area,
                    entry.unknown_area_name,
                    current.accuracy,
                    current.pseudo_area,
                    current.unknown_area_name,
                    current.priority,
                ) && !entry.offshore
            });
            if takes {
                best = Some(entry);
            }
        }
        best
    }

    /// Rows on each edge of each finite entry box, at the middle of the
    /// edge, and one representable value inside and outside it.
    #[cfg(test)]
    pub(crate) fn edge_rows(&self) -> Vec<(f64, f64)> {
        fn step(value: f64, up: bool) -> f64 {
            if value == 0.0 {
                let tiny = f64::from_bits(1);
                return if up { tiny } else { -tiny };
            }
            let bits = value.to_bits();
            f64::from_bits(if (value > 0.0) == up {
                bits + 1
            } else {
                bits - 1
            })
        }
        let around = |edge: f64| [step(edge, false), edge, step(edge, true)];
        let mut rows = Vec::new();
        for entry in &self.entries {
            let b = entry.bounds;
            if ![b.min_x, b.min_y, b.max_x, b.max_y]
                .iter()
                .all(|v| v.is_finite())
            {
                continue;
            }
            let (middle_x, middle_y) = ((b.min_x + b.max_x) / 2.0, (b.min_y + b.max_y) / 2.0);
            for edge in [b.min_x, b.max_x] {
                rows.extend(around(edge).map(|x| (x, middle_y)));
            }
            for edge in [b.min_y, b.max_y] {
                rows.extend(around(edge).map(|y| (middle_x, y)));
            }
        }
        rows
    }

    fn holds(&self, bounds: &CrsBox, x: f64, y: f64) -> bool {
        if bounds.contains(x, y) {
            return true;
        }
        match self.longitude_axis {
            Some(0) => {
                bounds.min_y <= y && y <= bounds.max_y && {
                    let longitude = normalize_longitude(x);
                    bounds.min_x <= longitude && longitude <= bounds.max_x
                }
            }
            Some(_) => {
                bounds.min_x <= x && x <= bounds.max_x && {
                    let longitude = normalize_longitude(y);
                    bounds.min_y <= longitude && longitude <= bounds.max_y
                }
            }
            None => false,
        }
    }
}

/// PROJ's list of usable entries for `candidates`, whose pieces are placed.
/// `slots[index]` is the index in [`RowChoice::candidates`] of candidate
/// `index`.
pub(crate) fn choice_entries(
    candidates: &[Candidate],
    slots: &[Option<usize>],
    swaps: bool,
    budget: &Preparation,
) -> Result<Vec<ChoiceEntry>> {
    budget.collect(
        candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| usable(candidate))
            .flat_map(|(index, candidate)| {
                candidate.pieces.iter().map(move |piece| ChoiceEntry {
                    candidate: slots[index],
                    rank: candidate.rank,
                    native: piece.source,
                    always_xy: if swaps {
                        piece.source.swapped()
                    } else {
                        piece.source
                    },
                    pseudo_area: piece.pseudo_area,
                    accuracy: proj_accuracy(candidate.accuracy_metres),
                    offshore: offshore(candidate),
                    unknown_area_name: unknown_area_name(candidate),
                    priority: priority_operation(&candidate.name),
                })
            }),
    )
}
