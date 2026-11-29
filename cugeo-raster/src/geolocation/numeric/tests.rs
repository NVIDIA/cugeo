// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier exact rational fixtures; no device/runtime or whole-grid claims.

use super::{
    boundary_signs, compare, cross, cross_sign, polynomial_signs, source_bounds, source_compare,
    Enclosure, Expansion, Numeric, Unresolved,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;

const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/geolocation_numeric/cases.tsv"
));
const INVALID_CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/geolocation_numeric/invalid.tsv"
));

fn order(value: Ordering) -> i32 {
    match value {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn encoded(interval: Enclosure) -> String {
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    format!("{:016x},{:016x}", bits(interval.lo), bits(interval.hi))
}

fn evaluate(kind: &str, a: &[f64], index: u64, center: bool) -> Numeric<String> {
    let interval = || Enclosure::new(a[0], a[1]);
    let other = || Enclosure::new(a[2], a[3]);
    let signs = match kind {
        "cell" | "boundary" => {
            let nodes = std::array::from_fn(|i| [a[2 * i], a[2 * i + 1]]);
            let query = [a[8], a[9]];
            if kind == "cell" {
                polynomial_signs(nodes, query)?.to_vec()
            } else {
                boundary_signs(nodes, query, [a[10], a[11]])?.to_vec()
            }
        }
        "cross" => vec![cross_sign([a[0], a[1]], [a[2], a[3]])?],
        "compare" => vec![compare(a[0], a[1])?],
        "affine_sign" => vec![source_compare(a[0], a[1], index, center, a[2], a[3])?],
        "affine" => return Ok(encoded(source_bounds(a[0], a[1], index, center, other()?)?)),
        "add" => return Ok(encoded(interval()?.add(other()?)?)),
        "sub" => return Ok(encoded(interval()?.sub(other()?)?)),
        "mul" => return Ok(encoded(interval()?.mul(other()?)?)),
        "div" => return Ok(encoded(interval()?.div(other()?)?)),
        _ => panic!("unrecognized fixture operation: {kind}"),
    };
    Ok(signs
        .into_iter()
        .map(|s| order(s).to_string())
        .collect::<Vec<_>>()
        .join(","))
}

fn compare_cases(cases: &str) -> BTreeMap<String, usize> {
    compare_cases_with(cases, evaluate)
}

fn compare_cases_with(
    cases: &str,
    evaluate: impl Fn(&str, &[f64], u64, bool) -> Numeric<String>,
) -> BTreeMap<String, usize> {
    let mut populations = BTreeMap::<String, usize>::new();
    for line in cases.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 7, "malformed fixture: {line}");
        let a: Vec<_> = fields[2]
            .split(',')
            .map(|s| f64::from_bits(u64::from_str_radix(s, 16).unwrap()))
            .collect();
        let result = evaluate(fields[1], &a, fields[3].parse().unwrap(), fields[4] == "1");
        let resolved = result.is_ok();
        let expected_failure = match fields[5] {
            "InvalidPrecondition" => Some(Unresolved::InvalidPrecondition),
            "NonFinite" => Some(Unresolved::NonFinite),
            "Underflow" => Some(Unresolved::Underflow),
            "Overflow" => Some(Unresolved::Overflow),
            "Unsupported" => Some(Unresolved::Unsupported),
            _ => None,
        };
        if let Some(reason) = expected_failure {
            assert_eq!(result, Err(reason), "{} {}", fields[0], fields[6]);
        } else {
            assert_eq!(
                result.as_deref(),
                Ok(fields[5]),
                "{} {}",
                fields[0],
                fields[6]
            );
        }
        *populations.entry(fields[1].to_string()).or_default() += 1;
        *populations
            .entry(if resolved { "resolved" } else { fields[5] }.to_string())
            .or_default() += 1;
    }
    populations
}

#[test]
fn invalid_preconditions_are_distinct_from_numerical_gaps() {
    let populations = compare_cases(INVALID_CASES);
    assert!(populations.get("InvalidPrecondition").copied().unwrap_or(0) > 0);
    assert!(!populations.contains_key("Unsupported"));
    println!("Invalid precondition populations: {populations:?}");
}

#[test]
fn fraction_predicates_and_tight_directed_enclosures() {
    let populations = compare_cases(CASES);
    for required in [
        "cross",
        "compare",
        "cell",
        "boundary",
        "affine",
        "affine_sign",
        "add",
        "sub",
        "mul",
        "div",
        "resolved",
        "NonFinite",
        "Underflow",
        "Overflow",
        "Unsupported",
    ] {
        assert!(
            populations.get(required).copied().unwrap_or(0) > 0,
            "empty comparison population: {required}"
        );
    }
    println!("Fraction comparison populations: {populations:?}");
}

#[test]
fn extended_exponents_preserve_fraction_signs_and_tight_bounds() {
    super::with_extended(|| {
        let evaluate = |kind: &str, a: &[f64], _: u64, _: bool| -> Numeric<String> {
            let values = a
                .iter()
                .map(|&v| Expansion::<1>::extended_scalar(v))
                .collect::<Numeric<Vec<_>>>()?;
            let bound = match kind {
                "add" => values[0].add::<1, 2>(&values[2])?.round::<3>()?,
                "mul" => values[0].mul::<1, 2>(&values[2])?.round::<3>()?,
                "div" => {
                    let q = super::quotient::<1, 1, 3>(&values[0], &values[2])?;
                    [q.lo, q.hi]
                }
                "cross" => {
                    let c: Expansion<4> = values[0]
                        .mul::<1, 2>(&values[3])?
                        .sub(&values[1].mul::<1, 2>(&values[2])?)?;
                    return Ok(order(c.sign()).to_string());
                }
                _ => panic!("unknown extended arithmetic operation"),
            };
            Ok(encoded(Enclosure::new(bound[0], bound[1])?))
        };
        let populations = compare_cases_with(
            include_str!("../../../tests/data/geolocation_numeric/extended.tsv"),
            evaluate,
        );
        for required in ["add", "mul", "div", "cross", "resolved", "Overflow"] {
            assert!(populations.get(required).copied().unwrap_or(0) > 0);
        }
        println!("Extended Fraction comparison populations: {populations:?}");
    });
}

#[test]
fn insufficient_expansion_capacity_cannot_report_a_sign() {
    let mut population = 0;
    for line in CASES.lines().skip(1) {
        let f: Vec<_> = line.split('\t').collect();
        if f[1] != "cross" || !f[6].split(',').any(|t| t == "cancellation") {
            continue;
        }
        let a: Vec<_> = f[2]
            .split(',')
            .map(|s| f64::from_bits(u64::from_str_radix(s, 16).unwrap()))
            .collect();
        let ax = Expansion::<1>::scalar(a[0]).unwrap();
        let ay = Expansion::<1>::scalar(a[1]).unwrap();
        let bx = Expansion::<1>::scalar(a[2]).unwrap();
        let by = Expansion::<1>::scalar(a[3]).unwrap();
        match cross([&ax, &ay], [&bx, &by]) {
            Err(Unresolved::Capacity) => population += 1,
            Ok(value) => assert_eq!(
                order(value.sign()).to_string(),
                f[5],
                "{}: false sign after exhaustion",
                f[0]
            ),
            Err(other) => panic!("unexpected outcome: {other:?}"),
        }
    }
    assert!(population > 0, "capacity exhaustion population is empty");
    println!("Exact predicates declining insufficient capacity: {population}");
}

#[test]
fn rational_checked_scratch_quotients_and_original_rows() {
    use super::{linear_point, polynomial, LinearPoint, RationalPoint, SourceAxis};
    fn scalar<const N: usize>(v: f64) -> Expansion<N> {
        Expansion::scalar(v).unwrap()
    }
    let ratio = RationalPoint::<1, 1, 3> {
        numerators: [scalar(1.0), scalar(0.0)],
        denominators: [scalar(3.0), scalar(1.0)],
    };
    let edge = 1.0 + f64::EPSILON;
    assert_eq!(ratio.compare_parameter(0, edge), Ok(Ordering::Less));
    let limited = RationalPoint::<1, 1, 1> {
        numerators: ratio.numerators.clone(),
        denominators: ratio.denominators.clone(),
    };
    assert_eq!(
        limited.compare_parameter(0, edge),
        Err(Unresolved::Capacity)
    );
    assert_eq!(
        scalar::<1>(1.0)
            .add::<1, 1>(&scalar(2.0_f64.powi(-100)))
            .map(|_| ()),
        Err(Unresolved::Capacity)
    );
    for (offset, step, center) in [
        (-1.0, 3.0, false),
        (2.0, -3.0, false),
        (-2.5, 3.0, true),
        (3.5, -3.0, true),
    ] {
        let axis = SourceAxis {
            offset,
            step,
            index: 0,
            center,
            extent: 1,
        };
        let parameter = ratio.enclosures().unwrap()[0];
        let physical = source_bounds(offset, step, 0, center, parameter).unwrap();
        let exact = if step > 0.0 { 0.0 } else { 1.0 };
        assert!(physical.lo <= exact && exact <= physical.hi);
        assert_eq!(
            ratio.compare_source(0, axis, (exact as u64).into()),
            Ok(Ordering::Equal)
        );
    }
    for (n, d, reason) in [
        (f64::MIN_POSITIVE, 2.0, Unresolved::Underflow),
        (2.0_f64.powi(1023), 0.5, Unresolved::Overflow),
    ] {
        let p = RationalPoint::<1, 1, 3> {
            numerators: [scalar(n), scalar(0.0)],
            denominators: [scalar(d), scalar(1.0)],
        };
        assert_eq!(p.enclosures(), Err(reason));
    }
    for (offset, step, center, reason) in [
        (f64::MAX, f64::MAX, false, Unresolved::Overflow),
        (0.0, f64::MIN_POSITIVE, true, Unresolved::Underflow),
    ] {
        let axis = SourceAxis {
            offset,
            step,
            index: if center { 0 } else { 1 },
            center,
            extent: 2,
        };
        assert_eq!(ratio.compare_source(0, axis, 0.into()), Err(reason));
    }
    let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
    let p = polynomial(nodes, [1.0, 0.5]).unwrap();
    let point: LinearPoint = linear_point(p.c.neg(), p.b.clone(), nodes, [1.0, 0.5])
        .unwrap()
        .unwrap();
    let rows = [(scalar(-0.5), scalar(1.0)), (scalar(-0.75), scalar(1.5))];
    assert_eq!(point.verify_rows(&rows), Ok(()));
    for k in 0..2 {
        let mut wrong = rows.clone();
        wrong[k].0 = scalar(-2.0);
        assert_eq!(
            point.verify_rows(&wrong),
            Err(Unresolved::InvalidPrecondition)
        );
    }
    assert!(matches!(
        linear_point(p.c.neg(), p.b, nodes, [2.0, 0.5]),
        Err(Unresolved::InvalidPrecondition)
    ));
}

#[test]
fn half_boundary_arithmetic_declines_are_numerical() {
    use super::SourceAxis;
    let edge = super::SourceBoundary {
        integer: u64::MAX,
        half: true,
    };
    let axis = SourceAxis {
        offset: f64::MAX,
        step: f64::MAX,
        index: 1,
        center: true,
        extent: 2,
    };
    assert_eq!(axis.compare(0.5, edge), Err(Unresolved::Overflow));
    let axis = SourceAxis {
        offset: 0.0,
        step: f64::MIN_POSITIVE,
        index: 0,
        center: false,
        extent: 2,
    };
    assert_eq!(axis.compare(0.25, 0.into()), Err(Unresolved::Underflow));
    let scalar = |v| Expansion::<1>::scalar(v).unwrap();
    let limited = super::RationalPoint::<1, 1, 1> {
        numerators: [scalar(1.0), scalar(1.0)],
        denominators: [scalar(3.0), scalar(3.0)],
    };
    let axis = SourceAxis {
        offset: 2.0_f64.powi(-100),
        step: 1.0,
        index: (1 << 53) + 1,
        center: true,
        extent: 2,
    };
    assert_eq!(
        limited.compare_source(0, axis, 0.into()),
        Err(Unresolved::Capacity)
    );
}
