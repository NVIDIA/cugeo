// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private retained-state fault controls; ordinary descriptors are qualified separately.
use super::{Enclosure, Point, Unresolved};
use crate::geolocation::cell::cell_tests::{fixture, with_fixture_geometry};
use crate::geolocation::inverse::completion::{complete, State};
use crate::geolocation::inverse::search::{query, Certificate, SearchResult, Witness};
use crate::warp::{AffinePlan, Interpolation, WarpOptions};

fn witness(id: &str, q: [f64; 2]) -> (Witness, AffinePlan) {
    with_fixture_geometry(fixture(id), false, false, |g| {
        let [h, w] = g.source_shape();
        let SearchResult::Unique(witness) = query(
            g,
            q,
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
        )
        .unwrap() else {
            panic!("unique witness")
        };
        let plan = AffinePlan::new(
            w,
            h,
            1,
            1,
            1,
            crate::DataType::U8,
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: 0.0,
            },
        )
        .unwrap();
        (witness, plan)
    })
}
fn point(w: &mut Witness) -> &mut Point {
    match &mut w.root.certificate {
        Certificate::Bilinear(crate::geolocation::inverse::bilinear::Point::Quadratic(p)) => p,
        _ => panic!("quadratic certificate"),
    }
}

#[test]
fn completion_assesses_adequacy_before_exhausted_or_stalled_work() {
    let (mut w, p) = witness("search_spent/f64", [9.0 / 16.0, 3.0 / 8.0]);
    let raw = point(&mut w).updates();
    assert!(raw > 0);
    loop {
        let previous = point(&mut w).branch.enclosure();
        point(&mut w).refine().unwrap();
        w.root.parameters = point(&mut w).enclosures().unwrap();
        if previous == point(&mut w).branch.enclosure() {
            break;
        }
    }
    assert_eq!(w.root.parameters, [Enclosure::new(0.25, 0.25).unwrap(); 2]);
    point(&mut w).branch.updates = 128;
    let saved = w.root.parameters;
    let result = complete(SearchResult::Unique(w), &p);
    assert!(matches!(result.state, State::Sample(_)));
    let mut w = result.witness.unwrap();
    assert_eq!(point(&mut w).updates(), 128);
    assert_eq!(w.root.parameters, saved);
}

#[test]
fn completion_keeps_both_last_valid_parameters_when_recovery_fails() {
    let (mut w, p) = witness("completion_lower_spent/f64", [9.0 / 16.0, 3.0 / 8.0]);
    let saved = w.root.parameters;
    assert!(point(&mut w).updates() > 0);
    // Both intervals remain valid; the wider live u forces denominator recovery
    // to exhaust the single remaining attempt before another valid v exists.
    point(&mut w).branch.bounds = Enclosure::new(-16.0, 16.0).unwrap();
    point(&mut w).branch.hint = None;
    point(&mut w).branch.updates = 127;
    let result = complete(SearchResult::Unique(w), &p);
    assert_eq!(result.state, State::Unresolved(Unresolved::WorkLimit));
    let mut w = result.witness.unwrap();
    assert_eq!(w.root.parameters, saved);
    assert_ne!(point(&mut w).branch.enclosure(), saved[0]);
    assert_eq!(point(&mut w).updates(), 128);
}

#[test]
fn completion_cannot_restart_an_inadequate_exhausted_certificate() {
    let (mut w, p) = witness("search_spent/f64", [9.0 / 16.0, 3.0 / 8.0]);
    let saved = w.root.parameters;
    point(&mut w).branch.hint = None;
    point(&mut w).branch.updates = 128;
    let result = complete(SearchResult::Unique(w), &p);
    assert_eq!(result.state, State::Unresolved(Unresolved::WorkLimit));
    assert_eq!(result.witness.unwrap().root.parameters, saved);
}

#[test]
fn immutable_source_proofs_can_materialize_without_remaining_updates() {
    let (mut w, p) = witness("search_spent/f64", [9.0 / 16.0, 3.0 / 8.0]);
    let saved = w.root.parameters;
    point(&mut w).branch.updates = 128;
    let result = complete(SearchResult::Unique(w), &p);
    let State::Sample(axes) = result.state else {
        panic!("exact quarter root source proof")
    };
    for a in axes {
        assert!(a.source.lo <= 0.25 && 0.25 <= a.source.hi);
        assert!(a.error.lo <= a.coordinate - 0.25 && a.coordinate - 0.25 <= a.error.hi);
        assert_eq!([a.lower, a.upper], [0, 0]);
    }
    let mut w = result.witness.unwrap();
    assert_eq!(w.root.parameters, saved);
    assert_eq!(point(&mut w).updates(), 128);
}

#[test]
fn completed_decisions_survive_a_real_irrational_refinement_stall() {
    let (mut w, p) = witness("completion_irrational/f64", [0.5, 0.5]);
    loop {
        match point(&mut w).refine() {
            Ok(_) => w.root.parameters = point(&mut w).enclosures().unwrap(),
            Err(reason) => {
                assert_eq!(reason, Unresolved::Rounding);
                break;
            }
        }
    }
    let spent = point(&mut w).updates();
    let saved = w.root.parameters;
    let result = complete(SearchResult::Unique(w), &p);
    assert!(matches!(result.state, State::Sample(_)));
    let mut w = result.witness.unwrap();
    assert_eq!(point(&mut w).updates(), spent);
    assert_eq!(w.root.parameters, saved);
}
