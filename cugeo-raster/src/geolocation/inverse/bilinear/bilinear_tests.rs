// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier exact cell-local recovery checks; no sampling or global claims.

use super::{solve, Deferred, Outcome};
use crate::geolocation::cell::{Cell, Domain, Outcome as CellOutcome};
use crate::geolocation::numeric::{quadratic, Enclosure, PointCertificate, SourceAxis, Unresolved};
use std::cmp::Ordering;

fn axis() -> SourceAxis {
    SourceAxis {
        offset: 0.0,
        step: 1.0,
        index: 0,
        center: false,
        extent: 2,
    }
}

fn cell(nodes: [[f64; 2]; 4], axes: [SourceAxis; 2], band: [[f64; 2]; 2]) -> Cell {
    let clipped = [0, 1].map(|k| axes[k].clip(Enclosure::new(band[k][0], band[k][1]).unwrap()));
    Cell {
        index: axes.map(|a| a.index as usize),
        nodes: Some(nodes),
        domain: Domain {
            axes,
            bounds: clipped[0].and_then(|u| clipped[1].map(|v| u.zip(v).map(|(u, v)| [u, v]))),
        },
        outcome: CellOutcome::Finite,
    }
}

const FOLD: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]];

struct RecoveryFixture {
    id: &'static str,
    descriptor: &'static str,
    index: [usize; 2],
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    axes: [SourceAxis; 2],
    band: [[u64; 2]; 2],
    kind: &'static str,
    degree: &'static str,
    tight: &'static [[[u64; 2]; 2]],
    identities: &'static [Option<quadratic::Identity>],
    half: &'static [[Ordering; 2]],
    physical: &'static [[Ordering; 4]],
    linear: &'static [&'static str],
}

include!("../../../../tests/data/geolocation_encoded/recovery.rs");

#[test]
fn independent_encoded_recovery_and_original_equations() {
    let mut population = std::collections::BTreeMap::<String, usize>::new();
    for f in RECOVERY {
        for padded in [false, true] {
            let c = if f.descriptor.is_empty() {
                cell(
                    f.nodes.map(|p| p.map(f64::from_bits)),
                    f.axes,
                    f.band.map(|b| b.map(f64::from_bits)),
                )
            } else {
                crate::geolocation::cell::cell_tests::fixture_cells(
                    crate::geolocation::cell::cell_tests::fixture(f.descriptor),
                    false,
                    padded,
                )
                .into_iter()
                .find(|c| c.index == f.index)
                .unwrap()
            };
            let result = solve(
                &c,
                f.query.map(f64::from_bits),
                &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
            );
            let kind = match result {
                Outcome::Absent => "Absent",
                Outcome::Deferred(Deferred::ZeroRecovery) => "ZeroRecovery",
                Outcome::Deferred(Deferred::Eliminant(reason)) => match reason {
                    quadratic::Deferred::Zero => "Zero",
                    quadratic::Deferred::Repeated => "Repeated",
                },
                Outcome::Finite(roots) => {
                    let roots: Vec<_> = roots.into_iter().flatten().collect();
                    assert_eq!(roots.len(), f.tight.len(), "{} multiplicity", f.id);
                    for (i, root) in roots.into_iter().enumerate() {
                        assert_eq!(root.index, c.index);
                        assert_eq!(root.domain.contains_point(&root.certificate), Ok(true));
                        assert_eq!(
                            match &root.certificate {
                                super::Point::Rational(_) => None,
                                super::Point::Quadratic(p) => Some(p.identity()),
                            },
                            f.identities[i],
                            "{} identity",
                            f.id
                        );
                        for k in 0..2 {
                            let [lo, hi] = f.tight[i][k].map(f64::from_bits);
                            assert!(
                                root.parameters[k].lo <= lo && root.parameters[k].hi >= hi,
                                "{} enclosure",
                                f.id
                            );
                            let left = root.certificate.compare_parameter(k, lo).unwrap();
                            let right = root.certificate.compare_parameter(k, hi).unwrap();
                            assert!(
                                left != Ordering::Less && right != Ordering::Greater,
                                "{} exact bracket",
                                f.id
                            );
                            if lo == hi {
                                assert_eq!((left, right), (Ordering::Equal, Ordering::Equal));
                            }
                            assert_eq!(
                                root.certificate.compare_parameter(k, 0.5),
                                Ok(f.half[i][k]),
                                "{} half",
                                f.id
                            );
                            for (e, edge) in [0, c.domain.axes[k].extent].into_iter().enumerate() {
                                assert_eq!(
                                    root.certificate.compare_source(
                                        k,
                                        c.domain.axes[k],
                                        (edge).into()
                                    ),
                                    Ok(f.physical[i][2 * k + e]),
                                    "{} physical",
                                    f.id
                                );
                            }
                        }
                    }
                    for (tag, value) in [
                        ("u64_index_v", c.domain.axes[1].index),
                        ("u64_extent_v", c.domain.axes[1].extent),
                    ] {
                        if value > 1_u64 << 53 {
                            *population.entry(tag.into()).or_default() += 1;
                        }
                    }
                    if !f.descriptor.is_empty()
                        && c.nodes.unwrap()[1] != c.nodes.unwrap()[2]
                        && c.domain.axes[0].extent != c.domain.axes[1].extent
                    {
                        *population
                            .entry("asymmetric_descriptor".into())
                            .or_default() += 1;
                    }
                    "Finite"
                }
                other => panic!("{}: unexpected {other:?}", f.id),
            };
            assert_eq!(kind, f.kind, "{} outcome", f.id);
            for &tag in f.linear {
                assert_eq!(f.degree, "Linear");
                *population.entry(tag.into()).or_default() += 1;
            }
            if f.descriptor.starts_with("linear_") {
                *population.entry(format!("new/{}", f.degree)).or_default() += 1;
            }
            *population
                .entry(format!(
                    "degree/{}/{}",
                    f.degree,
                    if f.descriptor.is_empty() {
                        "math"
                    } else {
                        "descriptor"
                    }
                ))
                .or_default() += 1;
            *population
                .entry(format!(
                    "{kind}/{}",
                    if f.descriptor.is_empty() {
                        "math"
                    } else {
                        "descriptor"
                    }
                ))
                .or_default() += 1;
        }
        for k in 0..2 {
            if f.descriptor.starts_with(&format!("linear_sliver{k}")) {
                *population.entry(format!("linear_sliver/{k}")).or_default() += 1;
            }
        }
    }
    let missing: Vec<_> = LINEAR_POPULATIONS
        .iter()
        .copied()
        .chain([
            "Finite/descriptor",
            "Absent/descriptor",
            "Finite/math",
            "Absent/math",
            "ZeroRecovery/math",
            "Zero/math",
            "degree/Constant/math",
            "degree/Linear/math",
            "degree/Constant/descriptor",
            "degree/Linear/descriptor",
            "ZeroRecovery/descriptor",
            "new/Linear",
            "new/Constant",
            "linear_sliver/0",
            "linear_sliver/1",
            "Repeated/math",
            "u64_index_v",
            "u64_extent_v",
            "asymmetric_descriptor",
        ])
        .filter(|tag| population.get(*tag).copied().unwrap_or(0) == 0)
        .collect();
    assert!(
        missing.is_empty(),
        "empty executed recovery populations: {missing:?}"
    );
    println!(
        "Recovery witnesses: {}; comparisons: {population:?}",
        RECOVERY.len()
    );
}

#[test]
fn both_identified_branches_and_carried_work() {
    let c = cell(FOLD, [axis(); 2], [[0.0, 1.0]; 2]);
    let Outcome::Finite(roots) = solve(
        &c,
        [1.0, 0.1875],
        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
    ) else {
        panic!("two roots required")
    };
    for (i, root) in roots.into_iter().enumerate() {
        let root = root.unwrap();
        assert_eq!(
            root.certificate.compare_parameter(0, [0.25, 0.75][i]),
            Ok(Ordering::Equal)
        );
        assert_eq!(
            root.certificate.compare_parameter(1, [0.75, 0.25][i]),
            Ok(Ordering::Equal)
        );
    }
    let query = [1.0, 2.0_f64.powi(-250)];
    let quadratic::Roots::Distinct(branches) = quadratic::classify(FOLD, query).unwrap() else {
        panic!()
    };
    for mut branch in branches {
        for _ in 0..120 {
            assert!(matches!(branch.refine(), Ok(_) | Err(Unresolved::Rounding)));
        }
        let quadratic::recovery::Recovered::Point(mut point) =
            quadratic::recovery::recover(branch, FOLD, query).unwrap()
        else {
            panic!()
        };
        assert_eq!(point.updates(), 120);
        point.enclosures().unwrap();
        assert_eq!(point.updates(), 120);
        for _ in 120..128 {
            assert!(matches!(point.refine(), Ok(_) | Err(Unresolved::Rounding)));
        }
        assert_eq!(point.refine(), Err(Unresolved::WorkLimit));
    }
    let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
    let query = [2.0_f64.powi(-140), 0.0];
    let quadratic::Roots::Distinct([_, mut branch]) = quadratic::classify(nodes, query).unwrap()
    else {
        panic!()
    };
    for _ in 0..120 {
        branch.refine().unwrap();
    }
    let quadratic::recovery::Recovered::Point(mut point) =
        quadratic::recovery::recover(branch, nodes, query).unwrap()
    else {
        panic!()
    };
    assert_eq!(point.enclosures(), Err(Unresolved::WorkLimit));
    assert_eq!(point.updates(), 128);
    // P10 is an exact root; both recovery components at u=1 are epsilon.
    // Independent coefficient intervals can still contain zero at a point.
    let epsilon = 2.0_f64.powi(-100);
    let nodes = [[1.0, 0.0], [0.0, 0.0], [2.0, 1.0], [epsilon, epsilon]];
    let quadratic::Roots::Distinct([mut branch, _]) = quadratic::classify(nodes, [0.0; 2]).unwrap()
    else {
        panic!()
    };
    while branch.enclosure() != Enclosure::new(1.0, 1.0).unwrap() {
        branch.refine().unwrap();
    }
    let quadratic::recovery::Recovered::Point(mut point) =
        quadratic::recovery::recover(branch, nodes, [0.0; 2]).unwrap()
    else {
        panic!()
    };
    let spent = point.updates();
    assert_eq!(point.compare_parameter(0, 1.0), Ok(Ordering::Equal));
    assert_eq!(point.compare_parameter(1, 0.0), Ok(Ordering::Equal));
    assert_eq!(point.enclosures(), Err(Unresolved::Rounding));
    assert_eq!(point.updates(), spent);
    let c = cell(nodes, [axis(); 2], [[0.0, 1.0]; 2]);
    assert!(matches!(
        solve(
            &c,
            [0.0; 2],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Outcome::Unresolved(Unresolved::Rounding)
    ));
}

#[test]
fn substitution_and_arithmetic_cannot_invent_roots() {
    let quadratic::Roots::Distinct(branches) = quadratic::classify(FOLD, [1.0, 0.1875]).unwrap()
    else {
        panic!()
    };
    for branch in branches {
        assert!(matches!(
            quadratic::recovery::recover(branch, FOLD, [1.0, 0.125]).unwrap(),
            quadratic::recovery::Recovered::Extraneous
        ));
    }
    for (x, y, reason) in [
        (600, -600, Unresolved::Overflow),
        (-600, 600, Unresolved::Underflow),
    ] {
        let scales = [2.0_f64.powi(x), 2.0_f64.powi(y)];
        let nodes = FOLD.map(|p| [p[0] * scales[0], p[1] * scales[1]]);
        let query = [scales[0], 0.1875 * scales[1]];
        let quadratic::Roots::Distinct(branches) = quadratic::classify(nodes, query).unwrap()
        else {
            panic!()
        };
        for (k, branch) in branches.into_iter().enumerate() {
            let quadratic::recovery::Recovered::Point(mut point) =
                quadratic::recovery::recover(branch, nodes, query).unwrap()
            else {
                panic!("same-input elimination proof")
            };
            let u = [0.25, 0.75][k];
            assert_eq!(point.compare_parameter(0, u), Ok(Ordering::Equal));
            let bounds = point.enclosures().unwrap();
            assert!(bounds[0].lo <= u && u <= bounds[0].hi);
            assert!(bounds[1].lo <= 1. - u && 1. - u <= bounds[1].hi);
        }
        let quadratic::Roots::Distinct(branches) = quadratic::classify(nodes, query).unwrap()
        else {
            panic!()
        };
        for branch in branches {
            // Negating both equations preserves roots and the eliminant, while
            // distinct input bits require the explicit substitution proof.
            assert!(
                matches!(quadratic::recovery::recover(branch, nodes.map(|p| p.map(|v| -v)), query.map(|v| -v)), Err(r) if r == reason)
            );
        }
        let c = cell(nodes, [axis(); 2], [[0.0, 1.0]; 2]);
        assert!(
            matches!(solve(&c, query, &mut crate::geolocation::numeric::Scratch::try_new().unwrap()), Outcome::Unresolved(r) if r == reason)
        );
    }
    let c = cell(FOLD, [axis(); 2], [[0.0, 1.0]; 2]);
    for reason in [
        Unresolved::Capacity,
        Unresolved::Overflow,
        Unresolved::Underflow,
        Unresolved::WorkLimit,
    ] {
        let c = Cell {
            domain: Domain {
                bounds: Err(reason),
                ..c.domain
            },
            ..c
        };
        assert!(
            matches!(solve(&c, [1.0, 0.1875], &mut crate::geolocation::numeric::Scratch::try_new().unwrap()), Outcome::Unresolved(r) if r == reason)
        );
    }
    for (scale, reason) in [
        (2.0_f64.powi(-300), Unresolved::Underflow),
        (2.0_f64.powi(300), Unresolved::Overflow),
    ] {
        let c = cell(
            FOLD.map(|p| p.map(|v| v * scale)),
            [axis(); 2],
            [[0.0, 1.0]; 2],
        );
        assert!(
            matches!(solve(&c, [scale, 0.1875*scale], &mut crate::geolocation::numeric::Scratch::try_new().unwrap()), Outcome::Unresolved(r) if r == reason)
        );
    }
}

#[test]
fn deferred_second_branch_cannot_hide_behind_first() {
    // u=0 has a point v=0; u=1 is extraneous with a zero recovery vector.
    let nodes = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
    let c = cell(nodes, [axis(); 2], [[0.0, 1.0]; 2]);
    assert!(matches!(
        solve(
            &c,
            [0.0; 2],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Outcome::Deferred(Deferred::ZeroRecovery)
    ));
    let mut c = c;
    for source in [
        CellOutcome::Empty,
        CellOutcome::Hole,
        CellOutcome::Unresolved(Unresolved::Capacity),
    ] {
        c.outcome = source;
        assert!(matches!(
            (
                source,
                solve(
                    &c,
                    [f64::NAN; 2],
                    &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
                )
            ),
            (CellOutcome::Empty, Outcome::Empty)
                | (CellOutcome::Hole, Outcome::Hole)
                | (
                    CellOutcome::Unresolved(Unresolved::Capacity),
                    Outcome::Unresolved(Unresolved::Capacity)
                )
        ));
    }
}

#[test]
fn coefficient_and_domain_errors_are_not_absence() {
    let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
    for (scale, reason) in [
        (2.0_f64.powi(600), Unresolved::Overflow),
        (2.0_f64.powi(-600), Unresolved::Underflow),
    ] {
        let nodes = nodes.map(|p| p.map(|v| v * scale));
        let query = [scale, 0.5 * scale];
        assert!(matches!(quadratic::classify(nodes,query), Err(r) if r == reason));
        assert!(
            matches!(solve(&cell(nodes,[axis();2],[[0.0,2.0];2]),query, &mut crate::geolocation::numeric::Scratch::try_new().unwrap()), Outcome::Unresolved(r) if r == reason)
        );
    }
    let c = cell(nodes, [axis(); 2], [[0.0, 2.0]; 2]);
    assert!(matches!(
        solve(
            &c,
            [f64::NAN, 0.5],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Outcome::Unresolved(Unresolved::NonFinite)
    ));
    for reason in [
        Unresolved::Capacity,
        Unresolved::Unsupported,
        Unresolved::Rounding,
    ] {
        let c = Cell {
            domain: Domain {
                bounds: Err(reason),
                ..c.domain
            },
            ..c
        };
        assert!(
            matches!(solve(&c,[1.0,0.5], &mut crate::geolocation::numeric::Scratch::try_new().unwrap()), Outcome::Unresolved(r) if r == reason)
        );
    }
}

#[test]
fn linear_recovery_and_enclosure_errors_remain_unresolved() {
    let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
    for (scale, reason) in [
        (2.0_f64.powi(400), Unresolved::Overflow),
        (2.0_f64.powi(-400), Unresolved::Underflow),
    ] {
        let nodes = nodes.map(|p| p.map(|v| v * scale));
        let query = [scale, 0.5 * scale];
        let quadratic::Roots::Linear(candidate) = quadratic::classify(nodes, query).unwrap() else {
            panic!("expected a linear parameter candidate")
        };
        assert!(matches!(candidate.recover(nodes, query), Err(r) if r == reason));
        assert!(
            matches!(solve(&cell(nodes, [axis(); 2], [[0.0, 2.0]; 2]), query, &mut crate::geolocation::numeric::Scratch::try_new().unwrap()),
            Outcome::Unresolved(r) if r == reason),
            "linear recovery failure became absence"
        );
    }
    let nodes = [
        [0.0, 0.0],
        [2.0_f64.powi(40), 0.0],
        [0.0, 1.0],
        [2.0_f64.powi(40), 1.0],
    ];
    let query = [2.0_f64.powi(-1000), 0.5];
    let c = cell(nodes, [axis(); 2], [[0.0, 2.0]; 2]);
    let quadratic::Roots::Linear(candidate) = quadratic::classify(nodes, query).unwrap() else {
        panic!("expected a linear parameter candidate")
    };
    let point = candidate.recover(nodes, query).unwrap().unwrap();
    assert_eq!(c.domain.contains_point(&point), Ok(true));
    assert_eq!(point.enclosures(), Err(Unresolved::Underflow));
    assert!(
        matches!(
            solve(
                &c,
                query,
                &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
            ),
            Outcome::Unresolved(Unresolved::Underflow)
        ),
        "linear enclosure failure became absence"
    );
}
