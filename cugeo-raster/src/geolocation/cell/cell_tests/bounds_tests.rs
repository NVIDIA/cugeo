// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier bounds against independent Fraction extrema and encoded queries.

use super::{
    fixture_cells, BTreeMap, BTreeSet, Domain, Enclosure, Outcome, SourceAxis, Unresolved, FIXTURES,
};
use crate::geolocation::cell::bounds::{Bounds, Query};
use crate::geolocation::cell::Cell;

struct BoundFixture {
    id: &'static str,
    cells: &'static [BoundCase],
}
struct BoundCase {
    index: [usize; 2],
    extrema: Option<[[[u64; 2]; 4]; 2]>,
    probes: &'static [([u64; 2], ExpectQuery)],
}
enum ExpectQuery {
    Candidate,
    Outside,
    Miss,
}
struct Model {
    id: &'static str,
    nodes: [[u64; 2]; 4],
    axes: [SourceAxis; 2],
    band: [[u64; 2]; 2],
    failure: Option<Unresolved>,
    expected: BoundCase,
}
include!("../../../../tests/data/geolocation_encoded/bounds.rs");

fn check(
    result: Bounds,
    expected: &BoundCase,
    label: &str,
    population: &mut BTreeMap<String, usize>,
) {
    let bounds = match result {
        Bounds::Finite(bounds) => bounds,
        _ => {
            assert!(
                expected.extrema.is_none(),
                "{label}: lost finite bounds: {result:?}"
            );
            return;
        }
    };
    let extrema = expected.extrema.expect("unexpected finite result");
    assert!(expected.probes.len() > 1, "missing reusable query probes");
    for (k, bound) in bounds.iter().enumerate() {
        assert_eq!(
            bound.lo,
            f64::from_bits(extrema[1][2 * k][0]),
            "{label}: tight lower"
        );
        assert_eq!(
            bound.hi,
            f64::from_bits(extrema[1][2 * k + 1][1]),
            "{label}: tight upper"
        );
    }
    *population.entry("finite".into()).or_default() += 1;
    for (rectangle, extrema) in ["exact", "outward"].into_iter().zip(extrema) {
        for k in 0..2 {
            assert!(
                bounds[k].lo <= f64::from_bits(extrema[2 * k][0]),
                "{label}: {rectangle} inward lower {k}"
            );
            assert!(
                bounds[k].hi >= f64::from_bits(extrema[2 * k + 1][1]),
                "{label}: {rectangle} inward upper {k}"
            );
        }
    }
    for u in [bounds[0].lo, bounds[0].hi] {
        for v in [bounds[1].lo, bounds[1].hi] {
            assert_eq!(
                result.query([u, v]),
                Query::Candidate,
                "{label}: closed boundary"
            );
        }
    }
    for (query, kind) in expected.probes {
        let actual = result.query(query.map(f64::from_bits));
        match kind {
            ExpectQuery::Candidate => assert_eq!(actual, Query::Candidate, "{label}: false miss"),
            ExpectQuery::Miss => assert_eq!(actual, Query::Miss, "{label}: lost exclusion"),
            ExpectQuery::Outside => assert!(matches!(actual, Query::Candidate | Query::Miss)),
        }
        *population.entry(format!("{actual:?}")).or_default() += 1;
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for query in [[bad, f64::MAX], [f64::MAX, bad]] {
            assert_eq!(
                result.query(query),
                Query::Unresolved(Unresolved::NonFinite)
            );
            *population
                .entry("query Unresolved(NonFinite)".into())
                .or_default() += 1;
        }
    }
}

#[test]
fn encoded_world_boxes_and_literal_queries() {
    encoded_boxes(|cells| cells.iter().map(Bounds::new).collect());
}

pub(in crate::geolocation) fn encoded_boxes(mut run: impl FnMut(&[Cell]) -> Vec<Bounds>) {
    assert_eq!(BOUNDS.len(), FIXTURES.len());
    let mut population = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for expected in BOUNDS {
        assert!(seen.insert(expected.id), "duplicate projected descriptor");
        let f = FIXTURES.iter().find(|f| f.id == expected.id).unwrap();
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            let cells = fixture_cells(f, expanded, padded);
            assert_eq!(cells.len(), expected.cells.len(), "{} missing cell", f.id);
            let results = run(&cells);
            assert_eq!(results.len(), cells.len(), "missing box result");
            let mut indices = BTreeSet::new();
            for e in expected.cells {
                assert!(indices.insert(e.index), "duplicate projected cell");
                let position = cells.iter().position(|c| c.index == e.index).unwrap();
                let c = &cells[position];
                let result = results[position];
                match c.outcome {
                    Outcome::Empty => assert_eq!(result, Bounds::Empty),
                    Outcome::Hole => assert_eq!(result, Bounds::Hole),
                    Outcome::Unresolved(reason) => {
                        assert_eq!(result, Bounds::Unresolved(reason))
                    }
                    Outcome::Finite => (),
                }
                *population
                    .entry(format!("outcome {:?}", c.outcome))
                    .or_default() += 1;
                check(result, e, f.id, &mut population);
            }
        }
    }
    for name in [
        "finite",
        "Candidate",
        "Miss",
        "outcome Empty",
        "outcome Hole",
        "outcome Unresolved(NonFinite)",
        "query Unresolved(NonFinite)",
    ] {
        assert!(
            population.get(name).copied().unwrap_or(0) > 0,
            "empty {name} population"
        );
    }
    println!(
        "bounds descriptor fixtures: {}; comparisons: {population:?}",
        seen.len()
    );
}

#[test]
fn large_integer_and_numerical_models() {
    model_boxes(|cells| cells.iter().map(Bounds::new).collect());
}

pub(in crate::geolocation) fn model_boxes(mut run: impl FnMut(&[Cell]) -> Vec<Bounds>) {
    let mut population = BTreeMap::new();
    for m in MODELS {
        let clipped = std::array::from_fn::<_, 2, _>(|k| {
            let [lo, hi] = m.band[k].map(f64::from_bits);
            m.axes[k].clip(Enclosure::new(lo, hi).unwrap())
        });
        let bounds = clipped[0].and_then(|u| clipped[1].map(|v| u.zip(v).map(|(u, v)| [u, v])));
        let c = Cell {
            index: [0, 0],
            nodes: Some(m.nodes.map(|p| p.map(f64::from_bits))),
            domain: Domain {
                axes: m.axes,
                bounds,
            },
            outcome: Outcome::Finite,
        };
        let results = run(std::slice::from_ref(&c));
        assert_eq!(results.len(), 1, "missing model box");
        let result = results[0];
        if let Some(reason) = m.failure {
            assert_eq!(
                result,
                Bounds::Unresolved(reason),
                "{} actual arithmetic, query {:?}",
                m.id,
                result.query([f64::MAX, 0.0])
            );
            assert_eq!(result.query([f64::MAX, 0.0]), Query::Unresolved(reason));
            *population.entry(format!("{reason:?}")).or_default() += 1;
        } else {
            check(result, &m.expected, m.id, &mut population);
        }
    }
    for kind in ["finite", "Underflow", "Overflow"] {
        assert!(
            population.get(kind).copied().unwrap_or(0) > 0,
            "empty model population: {kind}"
        );
    }
    println!(
        "bounds arithmetic models: {}; comparisons: {population:?}",
        MODELS.len()
    );
}

#[test]
fn empty_hole_uncertainty_and_missing_nodes() {
    let mut c = fixture_cells(
        FIXTURES
            .iter()
            .find(|f| !f.cells.is_empty() && f.cells[0].outcome == Outcome::Finite)
            .unwrap(),
        false,
        false,
    )
    .remove(0);
    c.nodes = None;
    assert_eq!(
        Bounds::new(&c),
        Bounds::Unresolved(Unresolved::InvalidPrecondition)
    );
    c.domain.bounds = Err(Unresolved::Capacity);
    assert_eq!(Bounds::new(&c), Bounds::Unresolved(Unresolved::Capacity));
    c.outcome = Outcome::Hole;
    assert_eq!(Bounds::new(&c).query([f64::NAN; 2]), Query::Hole);
    c.outcome = Outcome::Empty;
    assert_eq!(Bounds::new(&c).query([f64::NAN; 2]), Query::Empty);
    c.outcome = Outcome::Unresolved(Unresolved::NonFinite);
    c.domain.bounds = Ok(None);
    assert_eq!(Bounds::new(&c), Bounds::Empty);
    c.outcome = Outcome::Finite;
    c.nodes = Some([[f64::NAN; 2]; 4]);
    assert_eq!(Bounds::new(&c), Bounds::Empty);
    c.domain.bounds = Ok(Some([Enclosure::new(0.0, 1.0).unwrap(); 2]));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        c.nodes = Some([[0.0; 2], [1.0, 0.0], [0.0, 1.0], [value, 1.0]]);
        assert_eq!(Bounds::new(&c), Bounds::Unresolved(Unresolved::NonFinite));
    }
}

#[test]
fn admitted_nonfinite_reason_precedes_clipping_failure() {
    const X: &[u64] = &[f64::NAN.to_bits(), 1.0_f64.to_bits()];
    let base = FIXTURES
        .iter()
        .find(|f| f.id == "non_dyadic_affine/f64")
        .unwrap();
    for nodata in [None, Some(1.0_f64.to_bits())] {
        let fixture = super::Fixture {
            raw: [X, base.raw[1]],
            step: [1, base.step[1]],
            nodata,
            ..*base
        };
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            let c = fixture_cells(&fixture, expanded, padded).remove(0);
            assert_eq!(c.domain.bounds, Err(Unresolved::Underflow));
            let (outcome, bounds) = if nodata.is_some() {
                (Outcome::Hole, Bounds::Hole)
            } else {
                (
                    Outcome::Unresolved(Unresolved::NonFinite),
                    Bounds::Unresolved(Unresolved::NonFinite),
                )
            };
            assert_eq!(c.outcome, outcome);
            assert_eq!(Bounds::new(&c), bounds);
        }
    }
}
