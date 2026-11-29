// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier cell-local affine checks against exact encoded and analytical oracles.

use super::{affine, Isolated, Outcome};
use crate::geolocation::cell::cell_tests::{fixture, fixture_cells};
use crate::geolocation::cell::{Cell, Domain, Outcome as CellOutcome};
use crate::geolocation::numeric::{Enclosure, SourceAxis, Unresolved};
use std::cmp::Ordering;
use std::collections::BTreeMap;

struct AffineFixture {
    id: &'static str,
    index: [usize; 2],
    query: [u64; 2],
    tight: Option<[[u64; 2]; 2]>,
    enclosure: Option<[[u64; 2]; 2]>,
    physical: Option<[Ordering; 4]>,
    underflow: bool,
}

include!("../../../tests/data/geolocation_encoded/affine.rs");

struct RoundingFixture {
    id: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    tight: [[u64; 2]; 2],
    enclosure: [[u64; 2]; 2],
}

include!("../../../tests/data/geolocation_encoded/affine_witnesses.rs");

fn isolated(outcome: Outcome) -> Isolated {
    match outcome {
        Outcome::Isolated(root) => root,
        other => panic!("expected certified isolated root, got {other:?}"),
    }
}

#[test]
fn encoded_affine_roots_absence_and_layouts() {
    let mut population = BTreeMap::<String, usize>::new();
    for f in AFFINE {
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            let cells = fixture_cells(fixture(f.id), expanded, padded);
            let cell = cells.iter().find(|c| c.index == f.index).unwrap();
            let result = affine(cell, f.query.map(f64::from_bits));
            let kind = if f.underflow {
                assert!(
                    matches!(result, Outcome::Unresolved(Unresolved::Underflow)),
                    "{}: {result:?}",
                    f.id
                );
                "underflow"
            } else if let Some(tight) = f.tight {
                let root = isolated(result);
                assert_eq!(root.index, f.index);
                assert_eq!(root.domain.contains_point(&root.certificate), Ok(true));
                for (k, tight) in tight.into_iter().enumerate() {
                    let [lo, hi] = tight.map(f64::from_bits);
                    let [outer_lo, outer_hi] = f.enclosure.unwrap()[k].map(f64::from_bits);
                    let actual = root.parameters[k];
                    assert!(outer_lo <= actual.lo && actual.lo <= lo, "{} lower", f.id);
                    assert!(hi <= actual.hi && actual.hi <= outer_hi, "{} upper", f.id);
                    for (e, edge) in [0, root.domain.axes[k].extent].into_iter().enumerate() {
                        assert_eq!(
                            root.certificate
                                .compare_source(k, root.domain.axes[k], (edge).into()),
                            Ok(f.physical.unwrap()[2 * k + e]),
                            "{} physical edge",
                            f.id
                        );
                    }
                }
                "isolated"
            } else {
                assert!(
                    matches!(result, Outcome::Absent),
                    "{} {:?}: {result:?}",
                    f.id,
                    f.index
                );
                "absent"
            };
            *population
                .entry(format!("{kind}/{}", f.id.rsplit('/').next().unwrap()))
                .or_default() += 1;
        }
    }
    for dtype in ["f32", "f64"] {
        for kind in ["isolated", "absent"] {
            assert!(
                population
                    .get(&format!("{kind}/{dtype}"))
                    .copied()
                    .unwrap_or(0)
                    > 0
            );
        }
    }
    assert!(population.get("isolated/mixed").copied().unwrap_or(0) > 0);
    // The mixed encoded map has X=(encoded 1/5)*u with 0<=u<=1.
    for (expanded, padded) in [(false, false), (false, true), (true, true)] {
        let cells = fixture_cells(fixture("non_dyadic_affine/mixed"), expanded, padded);
        assert!(matches!(affine(&cells[0], [1.0, 0.5]), Outcome::Absent));
    }
    println!(
        "affine cells: {}; comparisons: {population:?}",
        AFFINE.len()
    );
}

fn axis() -> SourceAxis {
    SourceAxis {
        offset: 0.0,
        step: 1.0,
        index: 0,
        center: false,
        extent: 2,
    }
}

fn domain(axes: [SourceAxis; 2], band: [f64; 2]) -> Domain {
    Domain {
        axes,
        bounds: axes[0]
            .clip(Enclosure::new(band[0], band[1]).unwrap())
            .and_then(|u| {
                axes[1]
                    .clip(Enclosure::new(band[0], band[1]).unwrap())
                    .map(|v| Some([u.unwrap(), v.unwrap()]))
            }),
    }
}

fn cell(nodes: [[f64; 2]; 4], domain: Domain) -> Cell {
    Cell {
        index: [0, 0],
        nodes: Some(nodes),
        domain,
        outcome: CellOutcome::Finite,
    }
}

const IDENTITY: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

#[test]
fn determinant_cancellation_sign_degree_and_passthrough() {
    // det=(1+2^-27)*(1-2^-27)-1=-2^-54; rounded products lose its sign.
    let e = 2.0_f64.powi(-27);
    let mut nodes = [
        [0.0, 0.0],
        [1.0 + e, 1.0],
        [1.0, 1.0 - e],
        [2.0 + e, 2.0 - e],
    ];
    for swapped in [false, true] {
        let c = cell(nodes, domain([axis(); 2], [0.0, 2.0]));
        let root = isolated(affine(&c, [0.75 + e / 2.0, 0.75 - e / 4.0]));
        let uv = if swapped { [0.25, 0.5] } else { [0.5, 0.25] };
        assert_eq!(root.parameters, uv.map(|p| Enclosure::new(p, p).unwrap()));
        nodes.swap(1, 2);
    }
    let d = domain([axis(); 2], [0.0, 2.0]);
    let tiny = [[0.0, 0.0], [1.0, 0.0], [2.0_f64.powi(-54), 1.0], [1.0, 1.0]];
    assert!(matches!(
        affine(&cell(tiny, d), [0.5; 2]),
        Outcome::NonAffine
    ));
    let y_only = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 2.0]];
    assert!(matches!(
        affine(&cell(y_only, d), [0.5; 2]),
        Outcome::NonAffine
    ));
    let singular = [[0.0; 2], [1.0; 2], [2.0; 2], [3.0; 2]];
    assert!(matches!(
        affine(&cell(singular, d), [0.5; 2]),
        Outcome::Singular
    ));
    for (source, expected) in [
        (CellOutcome::Empty, "empty"),
        (CellOutcome::Hole, "hole"),
        (CellOutcome::Unresolved(Unresolved::NonFinite), "uncertain"),
    ] {
        let c = Cell {
            nodes: None,
            outcome: source,
            ..cell(IDENTITY, d)
        };
        let actual = match affine(&c, [f64::NAN; 2]) {
            Outcome::Empty => "empty",
            Outcome::Hole => "hole",
            Outcome::Unresolved(Unresolved::NonFinite) => "uncertain",
            other => panic!("{other:?}"),
        };
        assert_eq!(actual, expected);
    }
}

#[test]
fn exact_rational_physical_edges_and_adjacent_exterior_queries() {
    // World X=4+3*u. Physical coordinates give exact thirds, including negative parameters.
    let nodes = [[4.0, 0.0], [7.0, 0.0], [4.0, 1.0], [7.0, 1.0]];
    for (offset, step, center, queries, band) in [
        (-1.0, 3.0, false, [1.0_f64, 2.0], [0.0, 2.0]),
        (2.0, -3.0, false, [2.0, 1.0], [0.0, 2.0]),
        (2.5, -3.0, true, [1.0, 0.0], [-0.5, 1.5]),
        (-0.5, 3.0, true, [-1.0, 0.0], [-0.5, 1.5]),
    ] {
        let a = SourceAxis {
            offset,
            step,
            center,
            extent: 1,
            ..axis()
        };
        let c = cell(nodes, domain([a, axis()], band));
        for (edge, q) in queries.into_iter().enumerate() {
            let q = q + 4.0;
            let root = isolated(affine(&c, [q, 0.5]));
            assert_eq!(
                root.certificate.compare_source(0, a, (edge as u64).into()),
                Ok(Ordering::Equal)
            );
            let direction = if (edge == 0) == (step > 0.0) {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let exterior = f64::from_bits(if direction == Ordering::Less {
                q.to_bits() - 1
            } else {
                q.to_bits() + 1
            });
            assert!(
                matches!(affine(&c, [exterior, 0.5]), Outcome::Absent),
                "{a:?} {q}"
            );
        }
    }
    let a = SourceAxis {
        offset: -1.0,
        step: 3.0,
        extent: 1,
        ..axis()
    };
    let c = cell(IDENTITY, domain([a, axis()], [0.0, 2.0]));
    let bound = c.domain.bounds.unwrap().unwrap()[0];
    for u in [bound.lo, bound.hi] {
        assert!(
            matches!(affine(&c, [u, 0.5]), Outcome::Absent),
            "outward sliver {u}"
        );
    }
    for axes in [
        [
            SourceAxis {
                offset: -2.0,
                extent: 1,
                ..axis()
            },
            axis(),
        ],
        [SourceAxis {
            offset: -2.0,
            extent: 1,
            ..axis()
        }; 2],
    ] {
        let c = cell(IDENTITY, domain(axes, [0.0, 2.0]));
        isolated(affine(
            &c,
            [2.0, if axes[1].offset == 0.0 { 0.5 } else { 2.0 }],
        ));
    }
}

#[test]
fn large_integer_registration_and_arithmetic_uncertainty() {
    let base = 1_u64 << 53;
    for (a, u) in [
        (
            SourceAxis {
                offset: -(base as f64),
                index: base + 1,
                center: true,
                extent: 1,
                ..axis()
            },
            -0.5,
        ),
        (
            SourceAxis {
                offset: base as f64,
                extent: base + 1,
                ..axis()
            },
            1.0,
        ),
    ] {
        let c = cell(IDENTITY, domain([a, axis()], [-0.5, 1.5]));
        let root = isolated(affine(&c, [u, 0.5]));
        assert_eq!(
            root.certificate.compare_source(0, a, (a.extent).into()),
            Ok(Ordering::Equal)
        );
        assert!(matches!(affine(&c, [u + 0.125, 0.5]), Outcome::Absent));
    }
    let d = domain([axis(); 2], [0.0, 2.0]);
    let tiny = f64::MIN_POSITIVE;
    let c = cell(IDENTITY.map(|p| p.map(|v| v * tiny)), d);
    assert!(matches!(
        affine(&c, [tiny; 2]),
        Outcome::Unresolved(Unresolved::Underflow)
    ));
    let c = cell(IDENTITY.map(|p| p.map(|v| v * f64::MAX)), d);
    assert!(matches!(
        affine(&c, [1.0; 2]),
        Outcome::Unresolved(Unresolved::Overflow)
    ));
    assert!(matches!(
        affine(&cell(IDENTITY, d), [f64::NAN; 2]),
        Outcome::Unresolved(Unresolved::NonFinite)
    ));
    // Membership can exclude an enormous quotient before division would overflow.
    let c = cell([[0.0, 0.0], [tiny, 0.0], [0.0, 1.0], [tiny, 1.0]], d);
    assert!(matches!(affine(&c, [16.0, 0.0]), Outcome::Absent));
    // The exact root 2^-1100 is inside, but its binary64 quotient underflows.
    let huge = 2.0_f64.powi(600);
    let c = cell([[0.0, 0.0], [huge, 0.0], [0.0, 1.0], [huge, 1.0]], d);
    assert!(matches!(
        affine(&c, [2.0_f64.powi(-500), 0.0]),
        Outcome::Unresolved(Unresolved::Underflow)
    ));
    println!(
        "isolated certificate payload: {} bytes",
        std::mem::size_of::<Isolated>()
    );
}

#[test]
fn domain_comparison_declines_remain_unresolved() {
    use crate::geolocation::numeric::{self, AffineBranch};
    // Every query is P00: the exact root is zero and lies inside its domain.
    for (powers, axes, band, parameter_edge, source_edge, reason) in [
        (
            [512, 511],
            [axis(); 2],
            [0.0, 2.0],
            Some(2.0),
            None,
            Unresolved::Overflow,
        ),
        (
            [-511; 2],
            [SourceAxis {
                center: true,
                ..axis()
            }; 2],
            [-0.5, 1.5],
            Some(-0.5),
            None,
            Unresolved::Underflow,
        ),
        (
            [-511; 2],
            [SourceAxis {
                index: 2,
                offset: -2.0,
                center: true,
                ..axis()
            }; 2],
            [0.0, 1.5],
            Some(1.5),
            None,
            Unresolved::Underflow,
        ),
        (
            [500; 2],
            [SourceAxis {
                extent: 1 << 30,
                ..axis()
            }; 2],
            [0.0, 2.0],
            None,
            Some(1 << 30),
            Unresolved::Overflow,
        ),
        (
            [500; 2],
            [SourceAxis {
                offset: 2.0_f64.powi(30),
                extent: 1 << 31,
                ..axis()
            }; 2],
            [0.0, 2.0],
            None,
            Some(0),
            Unresolved::Overflow,
        ),
        (
            [-511; 2],
            [SourceAxis {
                index: 1,
                offset: -1.25,
                center: true,
                ..axis()
            }; 2],
            [0.0, 1.0],
            None,
            Some(0),
            Unresolved::Underflow,
        ),
    ] {
        let [b, c] = powers.map(|p| 2.0_f64.powi(p));
        let nodes = [[0.0; 2], [b, 0.0], [0.0, c], [b, c]];
        let c = Cell {
            index: axes.map(|a| a.index as usize),
            ..cell(nodes, domain(axes, band))
        };
        let bounds = c.domain.bounds.unwrap().unwrap();
        let AffineBranch::Root(point) = numeric::affine(nodes, [0.0; 2]).unwrap() else {
            panic!("nonsingular affine certificate required");
        };
        if let Some(edge) = parameter_edge {
            assert_eq!(point.compare_parameter(0, edge), Err(reason));
        } else {
            assert_eq!(
                point.compare_parameter(0, bounds[0].lo),
                Ok(Ordering::Equal)
            );
            assert_eq!(point.compare_parameter(0, bounds[0].hi), Ok(Ordering::Less));
            assert_eq!(
                point.compare_source(0, axes[0], (source_edge.unwrap()).into()),
                Err(reason)
            );
        }
        assert_eq!(c.domain.contains_point(&point), Err(reason));
        assert!(matches!(affine(&c, [0.0; 2]), Outcome::Unresolved(r) if r == reason));
    }
}

#[test]
fn inexact_certificate_sums_enclose_independent_roots() {
    let mut compared = 0;
    for f in ROUNDING {
        compared += 1;
        let c = cell(
            f.nodes.map(|p| p.map(f64::from_bits)),
            domain([axis(); 2], [0.0, 2.0]),
        );
        let root = isolated(affine(&c, f.query.map(f64::from_bits)));
        for (k, tight) in f.tight.into_iter().enumerate() {
            let [lo, hi] = tight.map(f64::from_bits);
            let [outer_lo, outer_hi] = f.enclosure[k].map(f64::from_bits);
            let actual = root.parameters[k];
            assert!(
                outer_lo <= actual.lo && actual.lo <= lo,
                "{} axis {k} lower",
                f.id
            );
            assert!(
                hi <= actual.hi && actual.hi <= outer_hi,
                "{} axis {k} upper",
                f.id
            );
        }
    }
    assert!(compared > 0);
    println!("analytical inexact-certificate witnesses: {compared}");
}
