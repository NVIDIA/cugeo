// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn resolution_epoch(
    selected: &Candidate,
    choice: Option<&RowChoice>,
    request: Option<EpochChoice>,
) -> std::result::Result<ResolvedEpoch, RejectionReason> {
    super::super::select::resolution_epoch(
        selected,
        choice,
        request,
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .map_err(|failure| match failure {
        crate::proj::crs::preparation::PreparationFailure::Detail(reason) => reason,
        crate::proj::crs::preparation::PreparationFailure::Call(error) => panic!("{error}"),
    })
}
use super::*;

fn located(rank: usize, accuracy: Option<f64>, area: Option<(&str, [f64; 4])>) -> Candidate {
    Candidate {
        accuracy_metres: accuracy,
        area_of_use: area.map(|(name, [west, south, east, north])| AreaOfUse {
            name: name.into(),
            west,
            south,
            east,
            north,
        }),
        ..candidate(rank, false, &[])
    }
}

/// Geographic boxes in degrees as their own source boxes, longitude first.
fn geographic(bounds: [f64; 4]) -> Vec<CrsBox> {
    pick::split(bounds[0], bounds[1], bounds[2], bounds[3])
        .map(|[west, south, east, north]| CrsBox {
            min_x: west,
            min_y: south,
            max_x: east,
            max_y: north,
        })
        .collect()
}

/// Candidates whose areas are placed in a longitude-first geographic source.
fn placed_geographic(candidates: &[Candidate]) -> Vec<Candidate> {
    let mut candidates = candidates.to_vec();
    for candidate in &mut candidates {
        let bounds = candidate
            .area_of_use
            .as_ref()
            .map_or([-180.0, -90.0, 180.0, 90.0], |area| {
                [area.west, area.south, area.east, area.north]
            });
        candidate.pieces = pick::split(bounds[0], bounds[1], bounds[2], bounds[3])
            .zip(geographic(bounds))
            .map(|(piece, source)| pick::AreaPiece {
                pseudo_area: pick::pseudo_area(piece),
                source,
            })
            .collect();
    }
    candidates
}

/// PROJ's per-point choice for a longitude-first geographic source, and
/// the checked region, with candidate 0 selected.
fn region_picks(
    candidates: &[Candidate],
    area_of_interest: Option<AreaOfInterest>,
) -> (Vec<Option<usize>>, PickRegion) {
    let candidates = placed_geographic(candidates);
    let interest = area_of_interest.map_or(vec![CrsBox::UNBOUNDED], |area| {
        geographic([area.west, area.south, area.east, area.north])
    });
    let (picks, region) = pick::per_point_picks(
        &candidates,
        Some(0),
        &interest,
        Some(0),
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    (picks.into_iter().collect(), region)
}

fn per_point_picks(
    candidates: &[Candidate],
    area_of_interest: Option<AreaOfInterest>,
) -> Vec<usize> {
    region_picks(candidates, area_of_interest)
        .0
        .into_iter()
        .map(|pick| pick.expect("a usable candidate holds every point of the region"))
        .collect()
}

fn alternative_ranks(
    candidates: &[Candidate],
    area_of_interest: Option<AreaOfInterest>,
) -> Vec<usize> {
    per_point_picks(candidates, area_of_interest)
        .into_iter()
        .filter(|&pick| pick != 0)
        .map(|pick| candidates[pick].rank)
        .collect()
}

const BOTH: [f64; 4] = [12.09, 47.73, 22.56, 51.06];
const WEST: [f64; 4] = [12.09, 48.58, 18.86, 51.06];
const EAST: [f64; 4] = [16.84, 47.73, 22.56, 49.61];

#[test]
fn a_more_accurate_overlapping_candidate_is_a_per_point_alternative() {
    let candidates = [
        located(0, Some(6.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west", WEST))),
        located(2, Some(1.0), Some(("east", EAST))),
    ];
    assert_eq!(alternative_ranks(&candidates, None), [1, 2]);
}

#[test]
fn an_area_of_interest_inside_one_candidate_area_leaves_proj_one_pick() {
    let inside_west = AreaOfInterest::new(14.0, 49.5, 14.8, 50.3).unwrap();
    let selected_fine = [
        located(0, Some(1.0), Some(("west", WEST))),
        located(1, Some(6.0), Some(("both", BOTH))),
        located(2, Some(1.0), Some(("east", EAST))),
    ];
    assert_eq!(per_point_picks(&selected_fine, Some(inside_west)), [0]);
    let selected_coarse = [
        located(0, Some(6.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west", WEST))),
        located(2, Some(1.0), Some(("east", EAST))),
    ];
    assert_eq!(per_point_picks(&selected_coarse, Some(inside_west)), [1]);
    let south_of_west = AreaOfInterest::new(19.0, 47.8, 22.0, 48.5).unwrap();
    assert_eq!(per_point_picks(&selected_coarse, Some(south_of_west)), [2]);
    let across = AreaOfInterest::new(12.0, 47.7, 22.6, 51.1).unwrap();
    assert_eq!(per_point_picks(&selected_coarse, Some(across)), [0, 1, 2]);
}

const MAINLAND: [f64; 4] = [-172.54, 23.81, -47.74, 86.46];
const ISLANDS: [f64; 4] = [-163.74, 15.56, -151.27, 25.58];
#[test]
fn an_equally_accurate_candidate_with_a_smaller_area_is_an_alternative() {
    let candidates = [
        located(0, Some(4.0), Some(("mainland", MAINLAND))),
        located(1, Some(4.0), Some(("islands", ISLANDS))),
    ];
    assert_eq!(per_point_picks(&candidates, None), [0, 1]);
    let mainland_only = AreaOfInterest::new(-125.0, 24.0, -66.0, 50.0).unwrap();
    assert_eq!(per_point_picks(&candidates, Some(mainland_only)), [0]);
    let islands_only = AreaOfInterest::new(-160.0, 24.0, -155.0, 25.5).unwrap();
    assert_eq!(
        per_point_picks(&candidates, Some(islands_only)),
        [1],
        "inside the smaller area PROJ picks only it, so resolution selects it"
    );
    let selected_islands = [
        located(0, Some(4.0), Some(("islands", ISLANDS))),
        located(1, Some(4.0), Some(("mainland", MAINLAND))),
    ];
    assert!(
        alternative_ranks(&selected_islands, None).is_empty(),
        "a larger area of equal accuracy does not replace the pick"
    );
}

#[test]
fn equal_accuracy_yields_to_no_equal_area_unnamed_area_or_priority_operation() {
    let same_area = [
        located(0, Some(1.0), Some(("one", WEST))),
        located(1, Some(1.0), Some(("other", WEST))),
    ];
    assert!(alternative_ranks(&same_area, None).is_empty());
    for name in ["", "unknown"] {
        let unnamed = [
            located(0, Some(4.0), Some(("mainland", MAINLAND))),
            located(1, Some(4.0), Some((name, ISLANDS))),
        ];
        assert!(alternative_ranks(&unnamed, None).is_empty(), "{name:?}");
    }
    let both_unnamed = [
        located(0, Some(4.0), Some(("unknown", MAINLAND))),
        located(1, Some(4.0), Some(("", ISLANDS))),
    ];
    assert_eq!(alternative_ranks(&both_unnamed, None), [1]);
    let mut priority = located(
        0,
        Some(1.0),
        Some(("Australia", [93.41, -60.55, 173.34, -8.47])),
    );
    priority.name = "Inverse of GDA94 to WGS 84 (1)".into();
    let candidates = [
        priority,
        located(
            1,
            Some(1.0),
            Some(("Tasmania", [143.83, -43.8, 148.5, -39.58])),
        ),
    ];
    assert!(alternative_ranks(&candidates, None).is_empty());
}

#[test]
fn less_accurate_disjoint_offshore_and_unusable_candidates_are_not_alternatives() {
    let mut missing_grid = located(4, Some(0.1), Some(("west", WEST)));
    missing_grid.grids = vec![GridRequirement {
        name: "absent.tif".into(),
        available: false,
        path: None,
    }];
    let mut not_instantiable = located(5, Some(0.1), Some(("west", WEST)));
    not_instantiable.instantiable = false;
    let mut ballpark = located(7, None, Some(("tiny", [14.0, 49.0, 14.1, 49.1])));
    ballpark.ballpark = true;
    let candidates = [
        located(0, Some(4.0), Some(("both", BOTH))),
        located(1, Some(8.0), Some(("west", WEST))),
        located(
            2,
            Some(1.0),
            Some(("elsewhere", [100.0, -40.0, 120.0, -10.0])),
        ),
        located(3, Some(1.0), Some(("Czechia - offshore", WEST))),
        missing_grid,
        not_instantiable,
        located(6, None, Some(("unknown accuracy", WEST))),
        ballpark,
    ];
    assert!(alternative_ranks(&candidates, None).is_empty());
}

#[test]
fn areas_across_the_antimeridian_and_unknown_areas_overlap_as_proj_splits_them() {
    let candidates = [
        located(
            0,
            Some(8.0),
            Some(("chain", [172.42, 51.3, -164.84, 54.34])),
        ),
        located(
            1,
            Some(2.0),
            Some(("west of the antimeridian", [-170.0, 50.0, -160.0, 55.0])),
        ),
        located(2, Some(2.0), None),
        located(3, Some(2.0), Some(("between", [-160.0, 50.0, 170.0, 55.0]))),
    ];
    assert_eq!(alternative_ranks(&candidates, None), [1, 2]);
}

#[test]
fn equal_accuracy_compares_the_area_pieces_that_contain_the_point() {
    let candidates = [
        located(
            0,
            Some(8.0),
            Some(("straddling", [179.0, 50.0, -150.0, 55.0])),
        ),
        located(
            1,
            Some(8.0),
            Some(("narrower than the whole", [175.0, 50.0, 179.5, 55.0])),
        ),
    ];
    assert!(
        alternative_ranks(&candidates, None).is_empty(),
        "PROJ compares with the one-degree piece east of 179, not the whole area"
    );
    let candidates = [
        located(
            0,
            Some(8.0),
            Some(("straddling", [179.0, 50.0, -150.0, 55.0])),
        ),
        located(1, Some(8.0), Some(("narrow", [-170.0, 50.0, -160.0, 55.0]))),
    ];
    assert_eq!(alternative_ranks(&candidates, None), [1]);
}

#[test]
fn a_pick_on_every_edge_does_not_hide_the_one_inside_the_cell() {
    let candidates = [
        located(0, Some(8.0), Some(("between", [-170.0, 50.0, 170.0, 55.0]))),
        located(
            1,
            Some(1.0),
            Some(("around the antimeridian", [170.0, 40.0, -170.0, 60.0])),
        ),
    ];
    assert_eq!(per_point_picks(&candidates, None), [0, 1]);
}

#[test]
fn a_selected_candidate_of_unknown_accuracy_yields_only_to_smaller_unknown_ones() {
    let candidates = [
        located(0, None, Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west", WEST))),
        located(2, None, Some(("east", EAST))),
        located(3, None, Some(("everywhere", [-180.0, -90.0, 180.0, 90.0]))),
    ];
    assert_eq!(alternative_ranks(&candidates, None), [2]);
}

#[test]
fn an_offshore_candidate_is_picked_first_but_never_replaces_a_pick() {
    let offshore_first = [
        located(0, Some(5.0), Some(("Java Sea - offshore", WEST))),
        located(1, Some(8.0), Some(("both", BOTH))),
    ];
    assert_eq!(per_point_picks(&offshore_first, None), [0]);
    let replaced = [
        located(0, Some(5.0), Some(("Java Sea - offshore", WEST))),
        located(1, Some(1.0), Some(("west", WEST))),
    ];
    assert_eq!(per_point_picks(&replaced, None), [1]);
    let blocked = [
        located(0, Some(8.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west - offshore", WEST))),
    ];
    assert_eq!(per_point_picks(&blocked, None), [0]);
}

#[test]
fn the_region_is_the_selected_area_narrowed_by_the_area_of_interest() {
    let candidates = [
        located(0, Some(4.0), Some(("mainland", MAINLAND))),
        located(1, Some(4.0), Some(("islands", ISLANDS))),
    ];
    let around = AreaOfInterest::new(-180.0, 0.0, -100.0, 30.0).unwrap();
    let (_, region) = region_picks(&candidates, Some(around));
    assert_eq!(
        region.boxes,
        [CrsBox {
            min_x: -172.54,
            min_y: 23.81,
            max_x: -100.0,
            max_y: 30.0,
        }]
    );
    assert!(region.contains(-150.0, 25.0));
    assert!(!region.contains(-150.0, 23.0), "south of the selected area");
    assert!(
        !region.contains(-90.0, 25.0),
        "east of the area of interest"
    );
    assert!(region.normalizes_longitude);
    assert!(region.contains(210.0, 25.0), "PROJ tests 210 as -150");
    assert!(region.contains(-150.0 - 360.0, 25.0));
    assert!(
        !region.contains(-150.0 - 720.0, 25.0),
        "PROJ's normalization keeps the sign of fmod and tests -870 as -510"
    );
    let swapped = region
        .swapped(&crate::proj::crs::preparation::Preparation::new(None, 0).unwrap())
        .unwrap();
    assert!(swapped.contains(25.0, 210.0));
    assert!(!swapped.contains(210.0, 25.0));
}

fn placed(boxes: &[[f64; 4]]) -> Vec<Candidate> {
    boxes
        .iter()
        .enumerate()
        .map(|(rank, bounds)| Candidate {
            pieces: vec![pick::AreaPiece {
                pseudo_area: pick::pseudo_area(*bounds),
                source: CrsBox {
                    min_x: bounds[0],
                    min_y: bounds[1],
                    max_x: bounds[2],
                    max_y: bounds[3],
                },
            }],
            ..located(rank, Some(8.0 - rank as f64), None)
        })
        .collect()
}

#[test]
fn rows_are_normalized_only_where_every_box_gives_proj_the_same_choice() {
    let world = [-f64::MAX, -f64::MAX, f64::MAX, f64::MAX];
    let (_, region) = pick::per_point_picks(
        &placed(&[MAINLAND, world]),
        Some(0),
        &[CrsBox::UNBOUNDED],
        Some(0),
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    assert!(
        region.normalizes_longitude,
        "an unbounded box holds every longitude"
    );
    let (picks, region) = pick::per_point_picks(
        &placed(&[MAINLAND, [100.0, 0.0, 200.0, 50.0]]),
        Some(0),
        &[CrsBox::UNBOUNDED],
        Some(0),
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    assert_eq!(picks.into_iter().collect::<Vec<_>>(), [Some(0)]);
    assert!(
        !region.normalizes_longitude,
        "PROJ picks the box past 180 at 190 but not at its normalized -170"
    );
    assert!(region.contains(-170.0, 25.0));
    assert!(!region.contains(190.0, 25.0));
}

/// The row choice over every row for a longitude-first geographic source.
fn row_choice_of(candidates: &[Candidate]) -> std::result::Result<RowChoice, String> {
    let placed = super::super::select::Placed {
        interest: vec![CrsBox::UNBOUNDED],
        longitude_axis: Some(0),
        swaps: false,
        visual_axis: Some(0),
    };
    super::super::select::row_choice(
        &placed,
        &placed_geographic(candidates),
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .map(|(choice, _)| choice)
    .map_err(|failure| match failure {
        crate::proj::crs::preparation::PreparationFailure::Detail(detail) => detail,
        crate::proj::crs::preparation::PreparationFailure::Call(error) => panic!("{error}"),
    })
}

#[test]
fn a_row_runs_the_candidate_proj_picks_for_its_point() {
    let candidates = [
        located(0, Some(6.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west", WEST))),
        located(2, Some(1.0), Some(("west again", WEST))),
        located(3, Some(1.0), Some(("east", EAST))),
    ];
    let choice = row_choice_of(&candidates).unwrap();
    let ranks: Vec<usize> = choice.candidates.iter().map(|c| c.rank).collect();
    assert_eq!(ranks, [0, 1, 3], "rank 2 never replaces rank 1");
    assert_eq!(
        choice.fallback,
        Some(0),
        "rank 0 is the first without grids"
    );
    assert_eq!(choice.entries[2].candidate, None);
    for axis_order in [AxisOrder::Native, AxisOrder::AlwaysXy] {
        let rows = choice.ordered(axis_order);
        for ((x, y), expected) in [
            ((14.0, 50.5), Some(1)),
            ((20.0, 48.0), Some(2)),
            ((17.5, 49.0), Some(2)),
            ((13.0, 48.0), Some(0)),
            ((10.0, 50.0), Some(0)),
            ((374.0, 50.5), Some(1)),
            ((-346.0, 50.5), Some(1)),
        ] {
            assert_eq!(rows.choose(x, y), expected, "({x}, {y})");
        }
    }
    let mut no_fallback = choice.ordered(AxisOrder::Native);
    no_fallback.fallback = None;
    assert_eq!(no_fallback.choose(10.0, 50.0), None);
    assert_eq!(no_fallback.choose(14.0, 50.5), Some(1));
}

#[test]
fn a_row_choice_reads_longitude_from_the_axis_proj_normalizes() {
    let candidates = [
        located(0, Some(6.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west", WEST))),
    ];
    let mut rows = row_choice_of(&candidates)
        .unwrap()
        .ordered(AxisOrder::Native);
    for entry in &mut rows.entries {
        entry.bounds = CrsBox {
            min_x: entry.bounds.min_y,
            min_y: entry.bounds.min_x,
            max_x: entry.bounds.max_y,
            max_y: entry.bounds.max_x,
        };
    }
    rows.longitude_axis = Some(1);
    assert_eq!(rows.choose(50.5, 374.0), Some(1));
    rows.longitude_axis = None;
    assert_eq!(rows.choose(50.5, 374.0), Some(0), "the fallback");
}

#[test]
fn a_row_choice_follows_proj_offshore_and_priority_rules() {
    let offshore = [
        located(0, Some(8.0), Some(("both", BOTH))),
        located(1, Some(1.0), Some(("west - offshore", WEST))),
        located(2, Some(1.0), Some(("east - offshore", EAST))),
    ];
    let choice = row_choice_of(&offshore);
    assert!(choice.is_ok());
    let rows = choice.unwrap().ordered(AxisOrder::AlwaysXy);
    assert_eq!(
        rows.choose(14.0, 50.5),
        Some(0),
        "an offshore entry never replaces"
    );
    let first_offshore = [
        located(0, Some(5.0), Some(("west - offshore", WEST))),
        located(1, Some(8.0), Some(("both", BOTH))),
    ];
    let rows = row_choice_of(&first_offshore)
        .unwrap()
        .ordered(AxisOrder::AlwaysXy);
    assert_eq!(rows.choose(14.0, 50.5), Some(0));
    assert_eq!(rows.choose(20.0, 48.0), Some(1));
    let priority = [
        Candidate {
            name: "GDA94 to WGS 84 (1)".into(),
            ..located(0, Some(3.0), Some(("both", BOTH)))
        },
        located(1, Some(3.0), Some(("west", WEST))),
        located(2, Some(1.0), Some(("east", EAST))),
    ];
    let choice = row_choice_of(&priority).unwrap();
    let ranks: Vec<usize> = choice.candidates.iter().map(|c| c.rank).collect();
    assert_eq!(ranks, [0, 2]);
    let rows = choice.ordered(AxisOrder::Native);
    assert_eq!(
        rows.choose(14.0, 50.5),
        Some(0),
        "equal accuracy keeps a priority pick"
    );
    assert_eq!(rows.choose(20.0, 48.0), Some(1));
}

#[test]
fn a_row_choice_refuses_a_candidate_it_picks_that_uses_grids() {
    let candidates = [
        located(0, Some(6.0), Some(("both", BOTH))),
        Candidate {
            grids: vec![GridRequirement {
                name: "west.tif".into(),
                available: true,
                path: None,
            }],
            ..located(1, Some(1.0), Some(("west", WEST)))
        },
    ];
    let error = row_choice_of(&candidates).unwrap_err();
    assert!(error.contains("west.tif"), "{error}");
    let unusable = [
        located(0, Some(6.0), Some(("both", BOTH))),
        candidate(1, false, &[("west.tif", false)]),
    ];
    assert!(
        row_choice_of(&unusable).is_ok(),
        "PROJ skips an unusable entry"
    );
}

fn s_jtsk(source: &str, target: &str, area_of_interest: Option<AreaOfInterest>) -> Resolution {
    resolve(&ResolutionRequest {
        preparation: None,
        source,
        target,
        area_of_interest,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap()
}

/// The name of the operation `proj_trans` runs for each row on PROJ's own
/// transformer for the pair, without an area of interest, and its output.
/// Rows are in the source CRS's native axis order. `None` is a row PROJ has no
/// operation for.
fn proj_operations(
    source: &str,
    target: &str,
    rows: &[(f64, f64)],
) -> Vec<Option<(String, (f64, f64))>> {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Coord {
        v: [f64; 4],
    }
    #[link(name = "proj")]
    unsafe extern "C" {
        fn proj_context_create() -> *mut c_void;
        fn proj_context_destroy(ctx: *mut c_void) -> *mut c_void;
        fn proj_context_set_enable_network(ctx: *mut c_void, enabled: c_int) -> c_int;
        fn proj_create_crs_to_crs(
            ctx: *mut c_void,
            source: *const c_char,
            target: *const c_char,
            area: *mut c_void,
        ) -> *mut c_void;
        fn proj_trans(operation: *mut c_void, direction: c_int, coord: Coord) -> Coord;
        fn proj_trans_get_last_used_operation(operation: *mut c_void) -> *mut c_void;
        fn proj_get_name(object: *const c_void) -> *const c_char;
        fn proj_destroy(object: *mut c_void) -> *mut c_void;
    }
    let (source, target) = (CString::new(source).unwrap(), CString::new(target).unwrap());
    unsafe {
        let ctx = proj_context_create();
        proj_context_set_enable_network(ctx, 0);
        let transformer =
            proj_create_crs_to_crs(ctx, source.as_ptr(), target.as_ptr(), std::ptr::null_mut());
        assert!(!transformer.is_null());
        let used = rows
            .iter()
            .map(|&(x, y)| {
                let out = proj_trans(
                    transformer,
                    1,
                    Coord {
                        v: [x, y, 0.0, f64::INFINITY],
                    },
                );
                let operation = proj_trans_get_last_used_operation(transformer);
                if operation.is_null() {
                    return None;
                }
                let name = CStr::from_ptr(proj_get_name(operation))
                    .to_string_lossy()
                    .into_owned();
                proj_destroy(operation);
                Some((name, (out.v[0], out.v[1])))
            })
            .collect();
        proj_destroy(transformer);
        proj_context_destroy(ctx);
        used
    }
}

#[test]
fn a_pair_proj_splits_per_point_runs_proj_pick_for_each_row() {
    let grid: Vec<(f64, f64)> = (0..40)
        .flat_map(|row| {
            (0..40).map(move |column| {
                let [west, south, east, north] = BOTH;
                (
                    south + (f64::from(row) + 0.5) * (north - south) / 40.0,
                    west + (f64::from(column) + 0.5) * (east - west) / 40.0,
                )
            })
        })
        .collect();
    let projected: Vec<(f64, f64)> = proj_operations("EPSG:4326", "EPSG:5514", &grid)
        .into_iter()
        .map(|used| used.expect("PROJ transforms the area of use").1)
        .collect();
    for (source, target, rows) in [
        ("EPSG:4326", "EPSG:5514", &grid),
        ("EPSG:5514", "EPSG:4326", &projected),
    ] {
        let resolution = s_jtsk(source, target, None);
        let choice = resolution
            .row_choice
            .as_ref()
            .expect("PROJ picks per point");
        assert!(choice.candidates.len() > 1, "{source} to {target}");
        let table = choice.ordered(AxisOrder::Native);
        let edges = table.edge_rows();
        assert!(!edges.is_empty());
        let rows: Vec<(f64, f64)> = rows.iter().copied().chain(edges).collect();
        let mut used = std::collections::BTreeSet::new();
        for (&(x, y), proj) in rows.iter().zip(proj_operations(source, target, &rows)) {
            let (name, _) = proj.expect("PROJ transforms the area of use");
            let row = table.choose(x, y).map(|slot| &choice.candidates[slot].name);
            assert_eq!(row, Some(&name), "{source} to {target} at ({x}, {y})");
            used.insert(name);
        }
        assert!(used.len() > 1, "PROJ runs several operations over the area");
        assert!(matches!(resolution.record(), Err(Error::Unsupported(_))));
        assert!(matches!(
            resolution.prepare_projection(None),
            Err(Error::Unsupported(_))
        ));
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let route = resolution.prepare_route(axis_order, None).unwrap();
            let routes = route.choice.as_ref().expect("a route per candidate");
            assert_eq!(routes.candidates.len(), choice.candidates.len());
            let mut next = 0;
            for candidate in &routes.candidates {
                assert_eq!(candidate.first_step, next);
                assert!(candidate.step_count > 0);
                next += candidate.step_count;
            }
            assert_eq!(next, route.steps.len());
        }
        let inside = s_jtsk(
            source,
            target,
            Some(AreaOfInterest::new(14.0, 49.5, 14.8, 50.3).unwrap()),
        );
        assert!(inside.row_choice.is_none());
        assert!(inside.pick_region.is_some());
    }
}

fn time_dependent(rank: usize, accuracy: f64, area: (&str, [f64; 4]), epoch: f64) -> Candidate {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    Candidate {
        stages: super::super::stages::parse_stages(
            &format!(
                "+proj=pipeline +step +proj=cart +ellps=GRS80 \
             +step +proj=helmert +x=1 +dx=0.001 +t_epoch={epoch} +convention=position_vector \
             +step +inv +proj=cart +ellps=GRS80"
            ),
            budget,
        )
        .unwrap(),
        ..located(rank, Some(accuracy), Some(area))
    }
}

#[test]
fn a_row_choice_refuses_candidates_that_take_different_epochs() {
    let reference = Some(EpochChoice::ReferenceEpoch);
    let same = [
        time_dependent(0, 6.0, ("both", BOTH), 2010.0),
        time_dependent(1, 1.0, ("west", WEST), 2010.0),
    ];
    let choice = row_choice_of(&same).unwrap();
    assert!(choice.candidates.len() > 1);
    assert_eq!(
        resolution_epoch(&same[0], Some(&choice), reference),
        Ok(ResolvedEpoch::ReferenceEpoch {
            decimal_year: 2010.0,
            stage: 1
        })
    );
    let different = [
        time_dependent(0, 6.0, ("both", BOTH), 2010.0),
        time_dependent(1, 1.0, ("west", WEST), 2015.0),
    ];
    let choice = row_choice_of(&different).unwrap();
    assert!(choice.candidates.len() > 1);
    assert_eq!(
        resolution_epoch(&different[0], None, reference),
        Ok(ResolvedEpoch::ReferenceEpoch {
            decimal_year: 2010.0,
            stage: 1
        }),
        "one candidate takes its own epoch"
    );
    let reason = resolution_epoch(&different[0], Some(&choice), reference).unwrap_err();
    assert!(
        matches!(reason, RejectionReason::PerRowChoiceUnavailable { .. }),
        "{reason:?}"
    );
    assert!(!reason.is_missing_resource(), "creation fails Unsupported");
}

#[test]
fn selection_takes_first_candidate_that_passes_rules() {
    let candidates = [
        candidate(0, false, &[("a.tif", false)]),
        candidate(1, true, &[]),
        candidate(2, false, &[("b.tif", true)]),
        candidate(3, false, &[]),
    ];
    let (index, skipped) = select(&candidates).unwrap();
    assert_eq!(index, 2);
    assert_eq!(
        skipped
            .iter()
            .map(|entry| entry.reason.clone())
            .collect::<Vec<_>>(),
        [
            SkipReason::MissingGrids {
                grids: vec!["a.tif".into()]
            },
            SkipReason::Ballpark
        ]
    );
}

#[test]
fn rejection_names_first_exact_candidate_and_its_missing_grids() {
    let candidates = [
        candidate(
            0,
            false,
            &[("a.tif", false), ("b.tif", true), ("c.tif", false)],
        ),
        candidate(1, false, &[("d.tif", false)]),
        candidate(2, true, &[]),
    ];
    assert_eq!(
        select(&candidates).unwrap_err(),
        RejectionReason::MissingGrids {
            rank: 0,
            name: "candidate 0".into(),
            grids: vec!["a.tif".into(), "c.tif".into()],
        }
    );
}

#[test]
fn a_proj_fault_while_checking_the_pick_region_is_a_proj_error() {
    let strip = AreaOfInterest::new(-160.0, 24.0, -155.0, 25.5).unwrap();
    let request = ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:4269",
        area_of_interest: Some(strip),
        resources: None,
        pin: None,
        epoch: None,
    };
    assert!(resolve(&request).unwrap().pick_region.is_some());
    let _fault = factory::PlacementFault::inject();
    let error = resolve(&request).unwrap_err();
    assert!(matches!(error, Error::Proj(_)), "{error:?}");
}

#[test]
fn a_pick_region_the_route_cannot_check_is_unsupported() {
    let grids = grid_directory("vertical-target", &["us_noaa_g2018u0.tif"]);
    let grids = ResourceDirectory::new(grids.path()).unwrap();
    for (source, target, resources) in [
        ("EPSG:4978", "EPSG:4277", None),
        ("EPSG:4979", "EPSG:5703", Some(&grids)),
    ] {
        let request = ResolutionRequest {
            preparation: None,
            source,
            target,
            area_of_interest: None,
            resources,
            pin: None,
            epoch: None,
        };
        assert!(
            candidates(&request).unwrap().len() > 1,
            "{source} to {target}"
        );
        let error = resolve(&request).unwrap_err();
        assert!(
            matches!(error, Error::Unsupported(_)),
            "{source} to {target}: {error:?}"
        );
    }
}

#[test]
fn a_definition_proj_does_not_resolve_is_an_invalid_crs() {
    let resolve_source = |source| {
        resolve(&ResolutionRequest {
            preparation: None,
            source,
            target: "EPSG:4326",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
    };
    for source in [
        "EPSG:999999",
        "not a CRS",
        "urn:ogc:def:coordinateOperation:EPSG::1173",
    ] {
        let error = resolve_source(source).unwrap_err();
        assert!(matches!(error, Error::InvalidCrs(_)), "{source}: {error:?}");
    }
    for source in [
        "+proj=longlat +datum=WGS84",
        "EPSG:9989@2020.0",
        "ITRF2014@2025.0",
    ] {
        let resolution = resolve_source(source);
        assert!(
            !matches!(resolution, Err(Error::InvalidCrs(_) | Error::Proj(_))),
            "{source}: {:?}",
            resolution.err()
        );
    }
}

#[test]
fn rejection_distinguishes_empty_and_ballpark_only_lists() {
    assert_eq!(select(&[]).unwrap_err(), RejectionReason::NoOperation);
    assert_eq!(
        select(&[candidate(0, true, &[])]).unwrap_err(),
        RejectionReason::OnlyBallpark
    );
}

#[test]
fn area_of_interest_rejects_invalid_bounds() {
    assert!(AreaOfInterest::new(-81.0, 26.0, -80.0, 27.0).is_ok());
    assert!(AreaOfInterest::new(170.0, -10.0, -170.0, 10.0).is_ok());
    assert!(AreaOfInterest::new(-81.0, 27.0, -80.0, 26.0).is_err());
    assert!(AreaOfInterest::new(f64::NAN, 26.0, -80.0, 27.0).is_err());
    assert!(AreaOfInterest::new(-181.0, 26.0, -80.0, 27.0).is_err());
}
