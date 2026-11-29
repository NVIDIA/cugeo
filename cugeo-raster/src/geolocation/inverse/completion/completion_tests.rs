// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier descriptor qualification; full-u64 controls below are arithmetic only.
use super::{
    complete, AffinePlan, AxisSample, Certificate, Completion, Enclosure, Interpolation, Ordering,
    Point, PointCertificate, SearchResult, SourceAxis, SourceBoundary, State, Unresolved, Witness,
};
use crate::geolocation::cell::cell_tests::{descriptor_ids, fixture, with_fixture_geometry};
use crate::geolocation::inverse::{bilinear, search};
use std::collections::{BTreeMap, BTreeSet};

struct CompletionFixture {
    id: &'static str,
    query: [u64; 2],
    requested: Interpolation,
    kind: &'static str,
    required: bool,
    tight: [[u64; 2]; 2],
    envelope: [[u64; 2]; 2],
    footprint: [[u64; 2]; 2],
    values: [u64; 4],
    pixels: [[u64; 2]; 3],
}
struct BoundaryFixture {
    solver: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    k: usize,
    parameter: u64,
    physical: [u64; 2],
    edge_bounds: [u64; 2],
    axis: SourceAxis,
    edge: SourceBoundary,
    expected: Ordering,
}
include!("../../../../tests/data/geolocation_encoded/completion.rs");

fn plan(shape: [usize; 2], interpolation: Interpolation) -> AffinePlan {
    AffinePlan::new(
        shape[0],
        shape[1],
        1,
        1,
        1,
        crate::DataType::U8,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        crate::warp::WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap()
}
fn updates(w: &Witness) -> Option<u8> {
    match &w.root.certificate {
        Certificate::Bilinear(Point::Quadratic(p)) => Some(p.updates()),
        _ => None,
    }
}

#[test]
fn decoded_descriptor_completion_and_fixed_sampler_bounds() {
    let expected: BTreeSet<_> = descriptor_ids().collect();
    for requested in [Interpolation::Nearest, Interpolation::Bilinear] {
        let ids: Vec<_> = COMPLETION
            .iter()
            .filter(|f| f.requested == requested)
            .map(|f| f.id)
            .collect();
        assert_eq!(
            ids.len(),
            expected.len(),
            "duplicate or missing completion descriptor"
        );
        assert_eq!(ids.into_iter().collect::<BTreeSet<_>>(), expected);
    }
    let mut counts = BTreeMap::<_, usize>::new();
    for f in COMPLETION {
        for (expanded, padded) in [(false, false), (false, true), (true, false)] {
            let g = fixture(f.id);
            let (p, search, coordinate, status) = with_fixture_geometry(g, expanded, padded, |g| {
                let [h, w] = g.source_shape();
                let native = crate::geolocation::InversePlan::new(g, f.requested).unwrap();
                let mut workspace = native.create_workspace(native.workspace_bytes()).unwrap();
                let q = f.query.map(f64::from_bits);
                let mut coordinates = [[-1.; 2]; 3];
                let mut statuses = [crate::warp::PixelStatus::SourceNodata; 3];
                native
                    .map_host(
                        &[q, [f64::NAN, 0.], q],
                        &mut coordinates,
                        &mut statuses,
                        &mut workspace,
                    )
                    .unwrap();
                assert_eq!(statuses[1], crate::warp::PixelStatus::CoordinateFailure);
                assert!(coordinates[1].iter().all(|v| v.is_nan()));
                assert_eq!(statuses[0], statuses[2], "workspace reuse: {}", f.id);
                if statuses[0] == crate::warp::PixelStatus::Valid {
                    assert_eq!(coordinates[0], coordinates[2]);
                }
                (
                    plan([w, h], f.requested),
                    search::query(
                        g,
                        q,
                        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                    )
                    .unwrap(),
                    coordinates[0],
                    statuses[0],
                )
            });
            let before = if let SearchResult::Unique(w) = &search {
                updates(w)
            } else {
                None
            };
            let result = complete(search, &p);
            let kind = match &result.state {
                State::Absent => "Absent",
                State::Ambiguous => "Ambiguous",
                State::Outside => "Outside",
                State::Unresolved(reason) => {
                    *counts.entry(format!("typed/{reason:?}")).or_default() += 1;
                    assert_eq!(
                        f.kind, "Unresolved",
                        "{} numerical decline: {reason:?}",
                        f.id
                    );
                    "Unresolved"
                }
                State::Sample(axes) => {
                    assert_eq!(
                        status,
                        crate::warp::PixelStatus::Valid,
                        "{} native status",
                        f.id
                    );
                    assert_eq!(
                        coordinate,
                        axes.map(|a| a.coordinate),
                        "{} native coordinate",
                        f.id
                    );
                    for (k, a) in axes.iter().enumerate() {
                        if a.source.lo == a.source.hi {
                            assert_eq!(a.coordinate, a.source.lo, "{} singleton {k}", f.id);
                        } else {
                            assert!(a.coordinate > 0.0);
                            let bits = a.coordinate.to_bits();
                            let below = f64::from_bits(bits - 1);
                            let above = f64::from_bits(bits + 1);
                            assert!(
                                below <= a.source.lo && a.source.hi <= above,
                                "{} materialized quantum {k}: {a:?}",
                                f.id
                            );
                        }
                        let [lo, hi] = f.tight[k].map(f64::from_bits);
                        let [el, eh] = f.envelope[k].map(f64::from_bits);
                        assert!(
                            a.source.lo <= lo && hi <= a.source.hi,
                            "{} source {k}: {:?}",
                            f.id,
                            a
                        );
                        assert!(
                            el <= a.source.lo && a.source.hi <= eh,
                            "{} quality {k}",
                            f.id
                        );
                        assert!(
                            a.error.lo <= a.coordinate - hi && a.coordinate - lo <= a.error.hi,
                            "{} error {k}",
                            f.id
                        );
                        assert_eq!([a.lower, a.upper], f.footprint[k], "{} footprint {k}", f.id);
                        if a.lower == a.upper {
                            assert_eq!(a.weight, 0.0);
                        }
                    }
                    if p.sampling() == Interpolation::Bilinear {
                        let mut value = f64::NAN;
                        let sampled = crate::warp::bilinear_sample::sample(
                            p.source_width,
                            p.source_height,
                            1,
                            (coordinate[0], coordinate[1]),
                            |_, _| true,
                            |row, col, _| {
                                let x = usize::from(col as u64 != axes[0].lower);
                                let y = usize::from(row as u64 != axes[1].lower);
                                f64::from_bits(f.values[x + 2 * y])
                            },
                            |_, v| value = v,
                        );
                        assert_eq!(sampled, crate::warp::PixelStatus::Valid);
                        for (i, value) in [
                            (value as f32) as f64,
                            value,
                            value.clamp(0.0, 255.0).round_ties_even(),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let [lo, hi] = f.pixels[i].map(f64::from_bits);
                            assert!(
                                lo <= value && value <= hi,
                                "{} sampler dtype {i}: {value} outside [{lo},{hi}]",
                                f.id
                            );
                            if lo == hi {
                                *counts.entry(format!("stable_bin/{i}")).or_default() += 1;
                            }
                        }
                    }
                    "Sample"
                }
            };
            assert_eq!(kind, f.kind, "{}", f.id);
            if kind != "Sample" {
                let expected = if matches!(kind, "Absent" | "Outside") {
                    crate::warp::PixelStatus::OutsideSource
                } else {
                    crate::warp::PixelStatus::CoordinateFailure
                };
                assert_eq!(status, expected, "{} native classification", f.id);
                assert!(
                    coordinate.iter().all(|v| v.is_nan()),
                    "{} invalid fill",
                    f.id
                );
            }
            *counts.entry(kind.to_string()).or_default() += 1;
            if f.required {
                *counts.entry("required".into()).or_default() += 1;
            }
            if let Some(before) = before {
                let after = updates(result.witness.as_ref().unwrap()).unwrap();
                assert!(
                    before <= after && after <= 128,
                    "original spent work retained"
                );
                if f.id.starts_with("completion_spent/") {
                    assert!(before > 0);
                }
            }
        }
    }
    for tag in [
        "Sample",
        "Absent",
        "Ambiguous",
        "Outside",
        "Unresolved",
        "stable_bin/0",
        "stable_bin/2",
    ] {
        assert!(counts[tag] > 0, "empty completion population: {tag}");
    }
    println!("Completion descriptor observations: {counts:?}");
    println!(
        "Payload bytes: completion={} axis={} witness={}",
        std::mem::size_of::<Completion>(),
        std::mem::size_of::<AxisSample>(),
        std::mem::size_of::<Witness>()
    );
}

#[test]
fn full_u64_half_boundaries_are_exact_arithmetic_controls() {
    let mut counts = BTreeMap::<_, usize>::new();
    for f in BOUNDARIES {
        let nodes = f.nodes.map(|p| p.map(f64::from_bits));
        let query = f.query.map(f64::from_bits);
        let certificate = if f.solver.starts_with("affine") {
            match crate::geolocation::numeric::affine(nodes, query).unwrap() {
                crate::geolocation::numeric::AffineBranch::Root(p) => Certificate::Affine(p),
                other => panic!("{other:?}"),
            }
        } else {
            let c = crate::geolocation::cell::Cell {
                index: [0, 0],
                nodes: Some(nodes),
                outcome: crate::geolocation::cell::Outcome::Finite,
                domain: crate::geolocation::cell::Domain {
                    axes: [SourceAxis {
                        offset: 0.0,
                        step: 1.0,
                        index: 0,
                        center: false,
                        extent: 2,
                    }; 2],
                    bounds: Ok(Some([Enclosure::new(0.0, 2.0).unwrap(); 2])),
                },
            };
            let bilinear::Outcome::Finite(roots) = bilinear::solve(
                &c,
                query,
                &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
            ) else {
                panic!("boundary solver")
            };
            Certificate::Bilinear(roots.into_iter().flatten().next().unwrap().certificate)
        };
        assert_eq!(
            certificate.compare_source(f.k, f.axis, f.edge),
            Ok(f.expected),
            "{} {:?}",
            f.solver,
            f.axis
        );
        assert_eq!(
            f.axis.compare(f64::from_bits(f.parameter), f.edge),
            Ok(f.expected)
        );
        let source = f
            .axis
            .bounds(
                Enclosure::new(f64::from_bits(f.parameter), f64::from_bits(f.parameter)).unwrap(),
            )
            .unwrap();
        assert_eq!([source.lo.to_bits(), source.hi.to_bits()], f.physical);
        if f.edge_bounds[0] == f.edge_bounds[1] {
            assert_eq!(f.edge.representable(), Ok(f64::from_bits(f.edge_bounds[0])));
        } else {
            assert_eq!(f.edge.representable(), Err(Unresolved::Rounding));
        }
        *counts
            .entry((f.solver, f.k, f.edge.half, f.expected))
            .or_default() += 1;
    }
    assert!(!counts.is_empty());
    println!("Arithmetic boundary populations: {counts:?}");
}

#[test]
fn effective_one_axis_sampling_and_original_search_classification() {
    for shape in [[4, 1], [1, 4]] {
        let p = plan(shape, Interpolation::Bilinear);
        assert_eq!(p.sampling(), Interpolation::Nearest);
    }
    let p = plan([2, 2], Interpolation::Nearest);
    for reason in [
        Unresolved::Capacity,
        Unresolved::Underflow,
        Unresolved::Overflow,
        Unresolved::Rounding,
        Unresolved::WorkLimit,
        Unresolved::Unsupported,
        Unresolved::NonFinite,
    ] {
        assert_eq!(
            complete(SearchResult::Unresolved(reason), &p).state,
            State::Unresolved(reason)
        );
    }
}

#[test]
fn large_extent_and_unrepresentable_footprint_are_arithmetic_controls() {
    for requested in [Interpolation::Nearest, Interpolation::Bilinear] {
        for offset in [0.0, 2.0_f64.powi(53)] {
            let mut w = with_fixture_geometry(fixture("search_spent/f64"), false, false, |g| {
                let SearchResult::Unique(w) = search::query(
                    g,
                    [9.0 / 16.0, 3.0 / 8.0],
                    &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                )
                .unwrap() else {
                    panic!("unique")
                };
                w
            });
            w.root.domain.axes[0].extent = u64::MAX;
            w.root.domain.axes[0].offset = offset;
            let p = plan([usize::MAX, 2], requested);
            let result = complete(SearchResult::Unique(w), &p);
            if offset != 0.0 && requested == Interpolation::Bilinear {
                assert_eq!(result.state, State::Unresolved(Unresolved::Rounding));
            } else {
                assert!(matches!(result.state, State::Sample(_)));
            }
        }
    }
}

#[test]
fn sampler_dimensions_must_match_the_unique_domain() {
    let search = with_fixture_geometry(fixture("search_spent/f64"), false, false, |g| {
        search::query(
            g,
            [9.0 / 16.0, 3.0 / 8.0],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
        )
        .unwrap()
    });
    assert_eq!(
        complete(search, &plan([3, 2], Interpolation::Nearest)).state,
        State::Unresolved(Unresolved::InvalidPrecondition)
    );
}

#[test]
fn bilinear_completion_preserves_the_mapped_pixel_at_an_integer_boundary() {
    use crate::geolocation::{
        CoordinateView, Coordinates, GeolocationGrid, Registration, RegistrationConvention,
    };
    let e = 2.0_f64.powi(-52);
    let x = [0.0, 1.0 + e, 0.0, 1.0 + e];
    let y = [0.0, 0.0, 1.0, 1.0];
    let crs = crate::Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
        },
        2,
        2,
        &crs,
        Registration::new(
            [e / 2.0, 0.0],
            [1.0, 1.0],
            RegistrationConvention::PixelCorner,
        )
        .unwrap(),
        None,
    )
    .unwrap();
    let result = complete(
        search::query(
            geometry,
            [1.0, 0.5],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
        )
        .unwrap(),
        &plan([2, 2], Interpolation::Bilinear),
    );
    let State::Sample(axes) = result.state else {
        panic!("{:?}", result.state);
    };
    // Exact source X is 1/(1+e)+e/2 = 1-e*(1-e)/(2*(1+e)), strictly below 1.
    assert_eq!(axes[0].coordinate.floor(), 0.0);
    assert_eq!([axes[0].lower, axes[0].upper], [0, 1]);
}
