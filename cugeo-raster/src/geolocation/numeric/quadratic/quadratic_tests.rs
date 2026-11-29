// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier exact algebraic oracle; no recovered v, domain or GPU claim.

use super::{classify, Branch, Deferred, Identity, Roots};
use crate::geolocation::numeric::{polynomial_signs, Enclosure, Numeric, Unresolved};
use std::cmp::Ordering;

struct QuadraticFixture {
    id: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    kind: &'static str,
    tight: &'static [[u64; 2]],
    bounds: &'static [[u64; 2]],
    probes: &'static [(u64, [Ordering; 2])],
    exhaust: bool,
}
include!("../../../../tests/data/geolocation_encoded/quadratic.rs");

fn roots(f: &QuadraticFixture) -> [Branch; 2] {
    match classify(
        f.nodes.map(|p| p.map(f64::from_bits)),
        f.query.map(f64::from_bits),
    )
    .unwrap()
    {
        Roots::Distinct(branches) => branches,
        other => panic!("{}: expected distinct branches, got {other:?}", f.id),
    }
}

fn contains(outer: Enclosure, inner: Enclosure) -> bool {
    outer.lo <= inner.lo && inner.hi <= outer.hi
}

fn interval(bits: [u64; 2]) -> Enclosure {
    Enclosure::new(f64::from_bits(bits[0]), f64::from_bits(bits[1])).unwrap()
}

// The refinement contract charges failed attempts and preserves the certificate.
fn refinement_attempt(branch: &mut Branch, root: Enclosure) -> Numeric<Enclosure> {
    let (before, identity, spent) = (branch.enclosure(), branch.identity(), branch.updates());
    let result = branch.refine();
    assert_eq!(branch.identity(), identity);
    assert!(contains(branch.enclosure(), root));
    if result == Err(Unresolved::WorkLimit) {
        assert_eq!(spent, 128);
        assert_eq!(branch.updates(), spent);
    } else {
        assert!(spent < 128);
        assert_eq!(branch.updates(), spent + 1);
    }
    match result {
        Ok(bounds) => {
            assert_eq!(bounds, branch.enclosure());
            assert!(contains(before, bounds));
        }
        Err(_) => assert_eq!(branch.enclosure(), before),
    }
    result
}

#[test]
fn independent_classification_identity_comparison_and_declared_bounds() {
    let mut compared = 0;
    for f in QUADRATIC {
        let nodes = f.nodes.map(|p| p.map(f64::from_bits));
        let query = f.query.map(f64::from_bits);
        let signs = polynomial_signs(nodes, query).unwrap();
        let result = classify(nodes, query).unwrap();
        let kind = match result {
            Roots::Absent => {
                assert!(signs[0] == Ordering::Equal || signs[3] == Ordering::Less);
                if signs[0] == Ordering::Equal {
                    "Constant"
                } else {
                    "Absent"
                }
            }
            Roots::Linear(_) => "Linear",
            Roots::Deferred(d) => match d {
                Deferred::Zero => "Zero",
                Deferred::Repeated => "Repeated",
            },
            Roots::Distinct(mut branches) => {
                assert_eq!(signs[3], Ordering::Greater);
                for (k, branch) in branches.iter_mut().enumerate() {
                    let identity = [Identity::Lower, Identity::Upper][k];
                    assert_eq!(branch.identity(), identity, "{} branch {k}", f.id);
                    assert_eq!(branch.polynomial.discriminant(), Ok(Ordering::Greater));
                    assert_eq!(branch.updates(), 0);
                    assert!(
                        contains(branch.enclosure(), interval(f.tight[k])),
                        "{} initial {k}",
                        f.id
                    );
                    for &(edge, expected) in f.probes {
                        assert_eq!(
                            branch.compare(f64::from_bits(edge)),
                            Ok(expected[k]),
                            "{} probe {k}",
                            f.id
                        );
                        compared += 1;
                    }
                    let declared = interval(f.bounds[k]);
                    let failure = REFINEMENT_FAILURES.iter().any(|&(id, _)| id == f.id);
                    while !failure && !contains(declared, branch.enclosure()) {
                        let previous = branch.enclosure();
                        branch
                            .refine()
                            .unwrap_or_else(|e| panic!("{} branch {k}: {e:?}", f.id));
                        assert!(contains(previous, branch.enclosure()));
                        assert!(
                            contains(branch.enclosure(), interval(f.tight[k])),
                            "{} inward {k}",
                            f.id
                        );
                        assert_eq!(branch.identity(), identity);
                    }
                    for &(edge, expected) in f.probes {
                        assert_eq!(
                            branch.compare(f64::from_bits(edge)),
                            Ok(expected[k]),
                            "{} refined {k}",
                            f.id
                        );
                    }
                }
                "Distinct"
            }
        };
        assert_eq!(kind, f.kind, "{}", f.id);
    }
    assert!(compared > 0, "no algebraic comparisons");
    println!(
        "Quadratic witnesses: {}; exact branch probes: {compared}",
        QUADRATIC.len()
    );
    println!(
        "Quadratic payload: branch={} bytes, roots={} bytes",
        std::mem::size_of::<Branch>(),
        std::mem::size_of::<Roots>()
    );
}

#[test]
fn carried_refinement_work_cannot_restart_or_become_absence() {
    let mut compared = 0;
    for f in QUADRATIC.iter().filter(|f| f.exhaust) {
        let [mut lower, _] = roots(f);
        for expected in 1..=64 {
            lower.refine().unwrap();
            assert_eq!(lower.updates(), expected);
        }
        let mut moved = lower;
        for expected in 65..=128 {
            moved.refine().unwrap();
            assert_eq!(moved.updates(), expected);
        }
        let before = moved.enclosure();
        for _ in 0..2 {
            assert_eq!(moved.refine(), Err(Unresolved::WorkLimit));
            assert_eq!(moved.updates(), 128);
            assert_eq!(moved.enclosure(), before);
            assert_eq!(moved.identity(), Identity::Lower);
        }
        assert!(contains(before, interval(f.tight[0])));
        assert!(!contains(interval(f.tight[0]), before));
        compared += 1;
    }
    assert!(compared > 0, "no work-limit witnesses");
}

#[test]
fn arithmetic_failure_is_typed_and_retains_the_certificate() {
    let f = QUADRATIC.iter().find(|f| f.kind == "Distinct").unwrap();
    for branch in roots(f) {
        for (edge, reason) in [
            (f64::NAN, Unresolved::NonFinite),
            (f64::from_bits(1), Unresolved::Underflow),
            (f64::MIN_POSITIVE, Unresolved::Underflow),
            (f64::MAX, Unresolved::Overflow),
        ] {
            let before = branch.enclosure();
            assert_eq!(branch.compare(edge), Err(reason));
            assert_eq!(branch.enclosure(), before);
        }
    }
    let fold = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]];
    for (scale, reason) in [
        (2.0_f64.powi(600), Unresolved::Overflow),
        (2.0_f64.powi(-300), Unresolved::Underflow),
        (2.0_f64.powi(-600), Unresolved::Underflow),
    ] {
        assert!(
            matches!(classify(fold.map(|p| p.map(|v| v*scale)), [scale, scale/8.0]), Err(e) if e == reason)
        );
    }
    let f = QUADRATIC
        .iter()
        .find(|f| f.kind == "Distinct" && f.tight[0][0] != f.tight[0][1])
        .unwrap();
    let [mut branch, _] = roots(f);
    let mut stalls = 0;
    for _ in 0..128 {
        let result = refinement_attempt(&mut branch, interval(f.tight[0]));
        if stalls > 0 {
            assert_eq!(result, Err(Unresolved::Rounding));
        }
        match result {
            Ok(_) => assert!(branch.enclosure().lo < branch.enclosure().hi),
            Err(Unresolved::Rounding) => stalls += 1,
            e => panic!("unexpected refinement outcome: {e:?}"),
        }
    }
    assert!(stalls > 0);
    for _ in 0..2 {
        assert_eq!(
            refinement_attempt(&mut branch, interval(f.tight[0])),
            Err(Unresolved::WorkLimit)
        );
    }
    println!("Charged rounding stalls: {stalls}");
}

#[test]
fn failed_refinement_preserves_identity_bounds_and_spends_work() {
    let mut failures = 0;
    for &(id, reason) in REFINEMENT_FAILURES {
        let f = QUADRATIC.iter().find(|f| f.id == id).unwrap();
        for (k, mut branch) in roots(f).into_iter().enumerate() {
            let root = interval(f.tight[k]);
            refinement_attempt(&mut branch, root).unwrap();
            for _ in 1..128 {
                assert_eq!(
                    refinement_attempt(&mut branch, root),
                    Err(reason),
                    "{id} branch {k}"
                );
                failures += 1;
            }
            for _ in 0..2 {
                assert_eq!(
                    refinement_attempt(&mut branch, root),
                    Err(Unresolved::WorkLimit)
                );
            }
        }
    }
    assert!(failures > 0, "no refinement arithmetic failures");
    println!("Charged refinement arithmetic failures: {failures}");
}

#[derive(Clone, Copy)]
enum Form {
    Raw,
    Denominator(usize),
    Parameter(usize, u64),
    Physical(usize, SourceAxis, u64),
    Source(SourceAxis, u64),
}

struct LinearFixture {
    id: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    alpha: &'static [u64],
    beta: &'static [u64],
    form: Form,
    expected: [Ordering; 2],
}

struct LinearFailure {
    id: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    alpha: u64,
    beta: u64,
    reason: Unresolved,
}

use crate::geolocation::numeric::expansion::Expansion;
use crate::geolocation::numeric::{components, SourceAxis};
include!("../../../../tests/data/geolocation_encoded/linear.rs");

fn summands<const N: usize>(bits: &[u64]) -> Numeric<Expansion<N>> {
    let mut sum = Expansion::<N>::scalar(0.0)?;
    for &b in bits {
        sum = sum.add(&Expansion::<1>::scalar(f64::from_bits(b))?)?;
    }
    Ok(sum)
}

fn coefficients(f: &LinearFixture) -> Numeric<(Expansion<40>, Expansion<76>)> {
    let (k, edge) = match f.form {
        Form::Raw => return Ok((summands(f.alpha)?, summands(f.beta)?)),
        Form::Denominator(k) => (k, 0.0),
        Form::Parameter(k, e) => (k, f64::from_bits(e)),
        Form::Physical(k, _, _) => (k, 0.0),
        Form::Source(axis, edge) => {
            let alpha = axis
                .difference(edge.into())?
                .add(&Expansion::<1>::scalar(0.0)?)?;
            let beta = Expansion::<76>::scalar(axis.step)?;
            assert_eq!(
                alpha.sub::<40, 80>(&summands(f.alpha)?)?.sign(),
                Ordering::Equal
            );
            assert_eq!(
                beta.sub::<76, 152>(&summands(f.beta)?)?.sign(),
                Ordering::Equal
            );
            return Ok((alpha, beta));
        }
    };
    let [e, b, c, d] = components::<4>(
        f.nodes.map(|p| f64::from_bits(p[k])),
        f64::from_bits(f.query[k]),
    )?;
    let (alpha, beta) = match f.form {
        Form::Physical(_, axis, edge) => {
            let g = axis.difference(edge.into())?;
            let step = Expansion::<1>::scalar(axis.step)?;
            let gc: Expansion<36> = g.mul(&c)?;
            let gd: Expansion<72> = g.mul(&d)?;
            (
                gc.sub(&step.mul::<4, 4>(&e)?)?,
                gd.sub(&step.mul::<4, 4>(&b)?)?,
            )
        }
        Form::Parameter(_, _) => {
            let edge = Expansion::<1>::scalar(edge)?;
            let ec: Expansion<4> = edge.mul(&c)?;
            let ed: Expansion<8> = edge.mul(&d)?;
            (e.add::<4, 40>(&ec)?.neg(), b.add::<8, 76>(&ed)?.neg())
        }
        _ => (
            c.add(&Expansion::<1>::scalar(0.0)?)?,
            d.add(&Expansion::<1>::scalar(0.0)?)?,
        ),
    };
    assert_eq!(
        alpha.sub::<40, 80>(&summands(f.alpha)?)?.sign(),
        Ordering::Equal,
        "{} alpha",
        f.id
    );
    assert_eq!(
        beta.sub::<76, 152>(&summands(f.beta)?)?.sign(),
        Ordering::Equal,
        "{} beta",
        f.id
    );
    Ok((alpha, beta))
}

#[test]
fn independent_linear_forms_at_identified_roots_preserve_state() {
    let mut compared = 0;
    for f in LINEAR_FORMS {
        let Roots::Distinct(mut branches) = classify(
            f.nodes.map(|p| p.map(f64::from_bits)),
            f.query.map(f64::from_bits),
        )
        .unwrap() else {
            panic!("{}: not distinct", f.id)
        };
        let (alpha, beta) = coefficients(f).unwrap();
        for (k, branch) in branches.iter_mut().enumerate() {
            let polynomial = format!("{:?}", branch.polynomial);
            for attempt in 0..=128 {
                let (bounds, identity, spent) =
                    (branch.enclosure(), branch.identity(), branch.updates());
                assert_eq!(
                    branch.sign_linear(&alpha, &beta),
                    Ok(f.expected[k]),
                    "{} branch {k}",
                    f.id
                );
                assert_eq!(
                    (branch.enclosure(), branch.identity(), branch.updates()),
                    (bounds, identity, spent)
                );
                assert_eq!(format!("{:?}", branch.polynomial), polynomial);
                compared += 1;
                if attempt < 128 {
                    let _ = branch.refine();
                }
            }
        }
    }
    assert!(compared > 0, "no linear forms compared");
    println!(
        "Linear witnesses: {}; fixture branch orders: {}; pre/post comparisons: {compared}",
        LINEAR_FORMS.len(),
        2 * LINEAR_FORMS.len()
    );
    println!(
        "Linear payloads: alpha={} beta={} scratch expansion={} bytes",
        std::mem::size_of::<Expansion<40>>(),
        std::mem::size_of::<Expansion<76>>(),
        std::mem::size_of::<Expansion<{ super::VALUE }>>()
    );
}

#[test]
fn linear_typed_failures_retain_the_original_certificate() {
    for f in LINEAR_FAILURES {
        let Roots::Distinct(branches) = classify(
            f.nodes.map(|p| p.map(f64::from_bits)),
            f.query.map(f64::from_bits),
        )
        .unwrap() else {
            panic!("{}: not distinct", f.id)
        };
        let alpha = Expansion::<1>::scalar(f64::from_bits(f.alpha)).unwrap();
        let beta = Expansion::<1>::scalar(f64::from_bits(f.beta)).unwrap();
        for branch in branches {
            let mut moved = branch;
            for _ in 0..3 {
                let before = format!("{moved:?}");
                assert_eq!(moved.sign_linear(&alpha, &beta), Err(f.reason), "{}", f.id);
                assert_eq!(format!("{moved:?}"), before);
                let _ = moved.refine();
            }
        }
    }
}

#[test]
fn linear_arithmetic_limits_preserve_pre_attempt_state() {
    let f = QUADRATIC.iter().find(|f| f.exhaust).unwrap();
    let [mut branch, _] = roots(f);
    for _ in 0..64 {
        branch.refine().unwrap();
    }
    let mut moved = branch;
    let polynomial = format!("{:?}", moved.polynomial);
    for spent in 64..=128 {
        let before = (moved.enclosure(), moved.identity(), moved.updates());
        assert_eq!(moved.updates(), spent);
        for (alpha, beta, reason) in [
            (1.0, f64::MAX, Unresolved::Overflow),
            (1.0, f64::MIN_POSITIVE, Unresolved::Underflow),
            (
                1.0,
                f64::from_bits(0x2000000000000001),
                Unresolved::Underflow,
            ),
        ] {
            assert_eq!(
                moved.sign_linear(
                    &Expansion::<1>::scalar(alpha).unwrap(),
                    &Expansion::<1>::scalar(beta).unwrap()
                ),
                Err(reason)
            );
            assert_eq!(
                (moved.enclosure(), moved.identity(), moved.updates()),
                before
            );
            assert_eq!(format!("{:?}", moved.polynomial), polynomial);
        }
        let alpha: Expansion<2> =
            summands(&[1.0_f64.to_bits(), 2.0_f64.powi(-100).to_bits()]).unwrap();
        let beta = Expansion::<1>::scalar(1.0).unwrap();
        assert_eq!(
            moved.linear_with_capacity::<2, 1, 1>(&alpha, &beta),
            Err(Unresolved::Capacity)
        );
        assert_eq!(
            (moved.enclosure(), moved.identity(), moved.updates()),
            before
        );
        // Constant forms need neither products nor local refinement work.
        assert_eq!(
            moved.sign_linear(&alpha, &Expansion::<0>::scalar(0.0).unwrap()),
            Ok(Ordering::Greater)
        );
        if spent < 128 {
            moved.refine().unwrap();
        }
    }
    let before = (moved.enclosure(), moved.identity(), moved.updates());
    for _ in 0..2 {
        assert_eq!(moved.refine(), Err(Unresolved::WorkLimit));
        assert_eq!(
            (moved.enclosure(), moved.identity(), moved.updates()),
            before
        );
    }
}

#[test]
fn proposed_edges_retain_independent_roots_and_exact_orders() {
    let mut compared = 0;
    for f in QUADRATIC.iter().filter(|f| f.kind == "Distinct") {
        for (k, mut branch) in roots(f).into_iter().enumerate() {
            let expected = interval(f.tight[k]);
            for _ in 0..16 {
                match branch.refine_with_hint() {
                    Ok(bound) => {
                        assert!(contains(bound, expected), "{} proposed enclosure {k}", f.id)
                    }
                    Err(_) => break,
                }
                for &(edge, orders) in f.probes {
                    assert_eq!(
                        branch.compare(f64::from_bits(edge)),
                        Ok(orders[k]),
                        "{} proposed branch {k}",
                        f.id
                    );
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 0, "empty exact trial-edge population");
}
