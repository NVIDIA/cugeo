// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier decoded-bit oracle queries; predicate fault controls are separate.
use super::{
    affine, bilinear, bounds, query, relation, scan, witness, Aggregate, Certificate, Isolated,
    Numeric, Ordering, Outcome, PointCertificate, Prepared, Relation, SearchResult, SourceAxis,
    SourceBoundary, Unresolved, Witness,
};
use crate::geolocation::cell::cell_tests::{
    descriptor_ids, fixture, fixture_cells, with_fixture_geometry,
};
use crate::geolocation::cell::{Cell, Cells};
use crate::geolocation::numeric::Enclosure;
use crate::geolocation::Coordinates;
use crate::memory::Residency;
use std::collections::BTreeMap;

struct Root {
    index: [usize; 2],
    tight: [[u64; 2]; 2],
}
struct SearchFixture {
    id: &'static str,
    query: [u64; 2],
    kind: &'static str,
    topology: &'static str,
    roots: &'static [Root],
    pairs: &'static [(usize, usize, Relation)],
}
include!("../../../../tests/data/geolocation_encoded/search.rs");

fn raw_bilinear(c: &Cell, q: [f64; 2], expected: &Root) -> Isolated<bilinear::Point> {
    let bilinear::Outcome::Finite(roots) = bilinear::solve(
        c,
        q,
        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
    ) else {
        panic!("expected roots")
    };
    roots
        .into_iter()
        .flatten()
        .find(|r| matches(r, expected))
        .unwrap()
}

fn raw_updates(root: &Isolated<bilinear::Point>) -> Option<u8> {
    match &root.certificate {
        bilinear::Point::Quadratic(p) => Some(p.updates()),
        _ => None,
    }
}

fn matches<T: PointCertificate>(root: &Isolated<T>, expected: &Root) -> bool {
    root.index == expected.index
        && (0..2).all(|k| {
            let [lo, hi] = expected.tight[k].map(f64::from_bits);
            matches!(
                root.certificate.compare_parameter(k, lo),
                Ok(Ordering::Equal | Ordering::Greater)
            ) && matches!(
                root.certificate.compare_parameter(k, hi),
                Ok(Ordering::Equal | Ordering::Less)
            )
        })
}
fn report(f: &SearchFixture, expected: &Root) -> Witness {
    let c = fixture_cells(fixture(f.id), false, true)
        .into_iter()
        .find(|c| c.index == expected.index)
        .unwrap();
    let q = f.query.map(f64::from_bits);
    match affine(&c, q) {
        Outcome::Isolated(root) => {
            assert!(matches(&root, expected), "{} exact affine root", f.id);
            witness(root, c.nodes.unwrap(), Certificate::Affine)
        }
        Outcome::NonAffine => {
            let root = raw_bilinear(&c, q, expected);
            witness(root, c.nodes.unwrap(), Certificate::Bilinear)
        }
        other => panic!("{} unexpected {other:?}", f.id),
    }
}
fn updates(w: &Witness) -> Option<u8> {
    match &w.root.certificate {
        Certificate::Bilinear(bilinear::Point::Quadratic(p)) => Some(p.updates()),
        _ => None,
    }
}
#[test]
fn admitted_descriptors_complete_search_and_pair_proofs() {
    let mut population = BTreeMap::<String, usize>::new();
    for id in descriptor_ids() {
        assert_eq!(
            SEARCH.iter().chain(GAPS).filter(|f| f.id == id).count(),
            1,
            "search projection descriptor membership: {id}"
        );
    }
    for f in SEARCH {
        for (expanded, padded, prepared) in [
            (false, false, false),
            (false, true, false),
            (true, true, false),
            (false, false, true),
            (false, true, true),
            (true, true, true),
        ] {
            let (result, spent) = with_fixture_geometry(fixture(f.id), expanded, padded, |g| {
                let q = f.query.map(f64::from_bits);
                let spent = if f.id.starts_with("search_spent/") {
                    let c = Cells::new(g).unwrap().next().unwrap().unwrap();
                    let raw = raw_bilinear(&c, q, &f.roots[0]);
                    let spent = raw_updates(&raw).unwrap();
                    assert!(spent > 0, "raw recovery must spend work");
                    Some(spent)
                } else {
                    None
                };
                let result = if prepared {
                    Prepared::new(g).unwrap().query(
                        q,
                        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                    )
                } else {
                    query(
                        g,
                        q,
                        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                    )
                };
                (result.unwrap(), spent)
            });
            let kind = match result {
                SearchResult::Absent => "Absent",
                SearchResult::Ambiguous => "Ambiguous",
                SearchResult::Unresolved(reason) => {
                    assert!(matches!(
                        reason,
                        Unresolved::NonFinite | Unresolved::Unsupported
                    ));
                    "Unresolved"
                }
                SearchResult::Unique(w) => {
                    assert!(
                        f.roots.iter().any(|r| matches(&w.root, r)),
                        "{} moved root",
                        f.id
                    );
                    if let Some(spent) = spent {
                        assert_eq!(
                            updates(&w),
                            Some(spent),
                            "search preserves raw solve work: {}",
                            f.id
                        );
                    }
                    "Unique"
                }
            };
            assert_eq!(kind, f.kind, "{} complete classification", f.id);
            *population.entry(kind.into()).or_default() += 1;
        }
        for &(a, b, ref expected) in f.pairs {
            let (a, b) = (report(f, &f.roots[a]), report(f, &f.roots[b]));
            let before = (updates(&a), updates(&b));
            assert_eq!(relation(&a, &b).as_ref(), Ok(expected), "{} pair", f.id);
            assert_eq!(
                relation(&b, &a).as_ref(),
                Ok(expected),
                "{} reversed pair",
                f.id
            );
            assert_eq!((updates(&a), updates(&b)), before, "immutable pair work");
            if before.0.is_some()
                && before.1.is_some()
                && (0..2).all(|k| {
                    a.root.parameters[k].lo <= b.root.parameters[k].hi
                        && b.root.parameters[k].lo <= a.root.parameters[k].hi
                })
            {
                *population.entry("quadratic_overlap".into()).or_default() += 1;
            }
            *population.entry(format!("{expected:?}")).or_default() += 1;
        }
    }
    for k in [
        "Absent",
        "Unique",
        "Ambiguous",
        "Unresolved",
        "Same",
        "Distinct",
        "quadratic_overlap",
    ] {
        assert!(
            population.get(k).copied().unwrap_or(0) > 0,
            "empty search population {k}"
        );
    }
    println!(
        "Search descriptors: {}; executed comparisons: {population:?}",
        SEARCH.len()
    );
}
#[test]
fn original_nonzero_recovery_work_moves_through_aggregation() {
    let f = SEARCH
        .iter()
        .find(|f| f.id == "search_spent_repeated/f64")
        .unwrap();
    let c = fixture_cells(fixture(f.id), false, true).remove(0);
    let raw = raw_bilinear(&c, f.query.map(f64::from_bits), &f.roots[0]);
    let spent = raw_updates(&raw).unwrap();
    assert!(spent > 0, "encoded denominator separation must spend work");
    let a = witness(raw, c.nodes.unwrap(), Certificate::Bilinear);
    assert_eq!(updates(&a), Some(spent), "witness preserves raw solve work");
    let b = report(f, f.roots.iter().find(|r| r.index == [2, 0]).unwrap());
    assert_eq!(relation(&a, &b), Ok(Relation::Distinct));
    assert_eq!(updates(&a), Some(spent));
    let (nodes, domain, parameters) = (a.nodes, a.root.domain, a.root.parameters);
    let mut aggregate = Aggregate::default();
    assert!(!aggregate.add(a));
    let SearchResult::Unique(a) = aggregate.finish() else {
        panic!()
    };
    assert_eq!(updates(&a), Some(spent));
    assert_eq!(a.nodes, nodes);
    assert_eq!(a.root.domain.bounds, domain.bounds);
    assert_eq!(a.root.parameters, parameters);
    let mut aggregate = Aggregate::default();
    assert!(!aggregate.add(a));
    assert!(aggregate.add(b));
    assert_eq!(
        updates(aggregate.representative.as_ref().unwrap()),
        Some(spent)
    );
    println!("Observed recovery updates before/after relation and moves: {spent}");
}

// These certificates control predicate difficulty, not descriptor/solver admission.
#[derive(Clone, Copy)]
struct Predicate {
    parameter: [f64; 2],
    failure: [Option<Unresolved>; 2],
}
impl PointCertificate for Predicate {
    fn compare_source_coordinate(&self, _: usize, _: SourceAxis, _: f64) -> Numeric<Ordering> {
        Err(Unresolved::Unsupported)
    }
    fn compare_parameter(&self, k: usize, edge: f64) -> Numeric<Ordering> {
        self.failure[k].map_or_else(|| Ok(self.parameter[k].partial_cmp(&edge).unwrap()), Err)
    }
    fn compare_source(&self, _: usize, _: SourceAxis, _: SourceBoundary) -> Numeric<Ordering> {
        unreachable!()
    }
}
fn controlled(
    index: [usize; 2],
    p: [f64; 2],
    failure: [Option<Unresolved>; 2],
) -> Witness<Predicate> {
    let f = SEARCH.iter().find(|f| f.id == "search_spent/f64").unwrap();
    let c = fixture_cells(fixture(f.id), false, false).remove(0);
    Witness {
        root: Isolated {
            index,
            domain: c.domain,
            parameters: [Enclosure::new(-2.0, 2.0).unwrap(); 2],
            certificate: Predicate {
                parameter: p,
                failure,
            },
        },
        nodes: [[0.0; 2]; 4],
    }
}
#[test]
fn predicate_difficulty_distinctness_and_constant_edge_controls() {
    let mut checks = 0;
    for k in 0..2 {
        let free = 1 - k;
        let mut index = [0; 2];
        index[k] = 1;
        for (left, right) in [(1.0, 0.0), (0.75, 0.0), (1.0, 0.25)] {
            let mut p = [0.5; 2];
            p[k] = left;
            let mut q = [0.5; 2];
            q[k] = right;
            let a = controlled([0; 2], p, [None; 2]);
            let b = controlled(index, q, [None; 2]);
            assert_eq!(
                relation(&a, &b),
                if left == 1.0 && right == 0.0 {
                    Err(Unresolved::Unsupported)
                } else {
                    Ok(Relation::Distinct)
                }
            );
            checks += 1;
        }
        for (left, right, same) in [
            (0.0, 0.0, true),
            (1.0, 1.0, true),
            (0.0, 0.5, false),
            (1.0, 0.5, false),
            (0.5, 0.0, false),
            (0.5, 1.0, false),
        ] {
            let mut p = [0.0; 2];
            p[k] = 1.0;
            p[free] = left;
            let mut q = [0.0; 2];
            q[free] = right;
            let a = controlled([0; 2], p, [None; 2]);
            let b = controlled(index, q, [None; 2]);
            let expected = if same {
                Ok(Relation::Same)
            } else {
                Err(Unresolved::Unsupported)
            };
            assert_eq!(relation(&a, &b), expected, "canonical constant-edge corner");
            assert_eq!(relation(&b, &a), expected, "reversed constant-edge corner");
            checks += 1;
        }
        for reason in [
            Unresolved::Capacity,
            Unresolved::Overflow,
            Unresolved::Underflow,
            Unresolved::WorkLimit,
            Unresolved::Rounding,
        ] {
            let mut failure = [None; 2];
            failure[k] = Some(reason);
            let a = controlled([0; 2], [0.5; 2], failure);
            let b = controlled(index, [0.5; 2], [None; 2]);
            assert_eq!(
                relation(&a, &b),
                Ok(Relation::Distinct),
                "other adjacent test proves distinct"
            );
            let mut q = [0.5; 2];
            q[k] = 0.0;
            let b = controlled(index, q, [None; 2]);
            assert_eq!(relation(&a, &b), Err(reason));
            let mut diagonal = index;
            diagonal[free] = 1;
            let b = controlled(diagonal, q, [None; 2]);
            assert_eq!(
                relation(&a, &b),
                Ok(Relation::Distinct),
                "other axis proves distinct"
            );
            checks += 3;
        }
    }
    let a = controlled([usize::MAX, 0], [1.0, 1.0], [None; 2]);
    let b = controlled([usize::MAX, 1], [1.0, 0.0], [None; 2]);
    assert_eq!(relation(&a, &b), Err(Unresolved::Overflow));
    let a = controlled([0; 2], [0.5; 2], [None; 2]);
    assert_eq!(relation(&a, &a), Err(Unresolved::InvalidPrecondition));
    println!("Private predicate controls: {checks}; canonical overflow and equal-index controls");
}
#[test]
fn structural_errors_and_uncertainty_are_not_absence() {
    let f = SEARCH.iter().find(|f| f.id == "search_spent/f64").unwrap();
    assert!(matches!(
        scan(
            std::iter::once(Err(crate::Error::Buffer("extent".into()))),
            [0.0; 2],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Err(crate::Error::Buffer(_))
    ));
    let mut c = fixture_cells(fixture(f.id), false, false).remove(0);
    c.outcome = crate::geolocation::cell::Outcome::Unresolved(Unresolved::WorkLimit);
    assert!(matches!(
        scan(
            std::iter::once(Ok(c)),
            [0.0; 2],
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Ok(SearchResult::Unresolved(Unresolved::WorkLimit))
    ));
}

#[test]
fn uncertain_identity_retains_representative_and_later_distinctness() {
    let f = SEARCH
        .iter()
        .find(|f| f.id == "search_vertical/f64")
        .unwrap();
    let mut a = report(f, &f.roots[0]);
    let mut b = report(f, &f.roots[1]);
    // Private constant-edge proof control; these are not degenerate solver outputs.
    a.nodes = [[0.0; 2]; 4];
    b.nodes = [[0.0; 2]; 4];
    assert_eq!(relation(&a, &b), Err(Unresolved::Unsupported));
    let mut aggregate = Aggregate::default();
    assert!(!aggregate.add(a));
    assert!(!aggregate.add(b));
    assert!(matches!(
        aggregate.finish(),
        SearchResult::Unresolved(Unresolved::Unsupported)
    ));
    let mut aggregate = Aggregate {
        uncertainty: Some(Unresolved::Capacity),
        ..Aggregate::default()
    };
    assert!(!aggregate.add(report(f, &f.roots[0])));
    let mut remote = report(f, &f.roots[1]);
    remote.root.index[0] = 3;
    assert!(aggregate.add(remote));
}

#[test]
fn unknown_box_can_be_settled_by_an_independent_cell_proof() {
    let f = SEARCH.iter().find(|f| f.id == "search_spent/f64").unwrap();
    let mut c = fixture_cells(fixture(f.id), false, false).remove(0);
    // Private arithmetic control: X=2^1023+2^1022*u, Y=v has inverse (0,0) at Q=(2^1023,0).
    c.nodes = Some([
        [2.0_f64.powi(1023), 0.0],
        [3.0 * 2.0_f64.powi(1022), 0.0],
        [2.0_f64.powi(1023), 1.0],
        [3.0 * 2.0_f64.powi(1022), 1.0],
    ]);
    assert!(matches!(
        bounds::Bounds::new(&c),
        bounds::Bounds::Unresolved(Unresolved::Overflow)
    ));
    let result = scan(
        std::iter::once(Ok(c)),
        [2.0_f64.powi(1023), 0.0],
        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
    )
    .unwrap();
    let SearchResult::Unique(w) = result else {
        panic!("{result:?}")
    };
    for k in 0..2 {
        assert_eq!(
            w.root.certificate.compare_parameter(k, 0.0),
            Ok(Ordering::Equal)
        );
    }
}

#[test]
fn one_solve_provenance_does_not_depend_on_overlapping_snapshots() {
    let f = SEARCH
        .iter()
        .find(|f| f.id == "eligible_fold_irrational/f64")
        .unwrap();
    let c = fixture_cells(fixture(f.id), false, false).remove(0);
    let bilinear::Outcome::Finite([Some(a), Some(b)]) = bilinear::solve(
        &c,
        f.query.map(f64::from_bits),
        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
    ) else {
        panic!()
    };
    assert_eq!(
        a.parameters[0], b.parameters[0],
        "broad Cauchy snapshots overlap"
    );
    assert!(f.roots.iter().any(|r| matches(&a, r)) && f.roots.iter().any(|r| matches(&b, r)));
    assert!(matches!(
        scan(
            std::iter::once(Ok(c)),
            f.query.map(f64::from_bits),
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Ok(SearchResult::Ambiguous)
    ));
}

#[test]
fn uncertainty_before_proved_pair_does_not_stop_traversal() {
    let f = SEARCH
        .iter()
        .find(|f| f.id == "ambiguity_and_unresolved/f64")
        .unwrap();
    let cells = fixture_cells(fixture(f.id), false, true);
    assert!(matches!(
        cells.last().unwrap().outcome,
        crate::geolocation::cell::Outcome::Unresolved(Unresolved::NonFinite)
    ));
    assert!(matches!(
        scan(
            cells.into_iter().rev().map(Ok),
            f.query.map(f64::from_bits),
            &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
        ),
        Ok(SearchResult::Ambiguous)
    ));
}

#[test]
fn admitted_degeneracies_remain_unresolved_until_certified() {
    for f in GAPS {
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            for prepared in [false, true] {
                let result = with_fixture_geometry(fixture(f.id), expanded, padded, |g| {
                    let point = f.query.map(f64::from_bits);
                    if prepared {
                        Prepared::new(g)?.query(
                            point,
                            &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                        )
                    } else {
                        query(
                            g,
                            point,
                            &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                        )
                    }
                })
                .unwrap();
                assert!(
                    matches!(result, SearchResult::Unresolved(Unresolved::Unsupported)),
                    "{} continuum capability gap: {result:?}",
                    f.id
                );
            }
        }
    }
    for (id, q) in [
        ("continuum_and_unresolved/f64", [5.0, 0.5]),
        ("linear_zero_vector/f64", [0.0, 0.0]),
    ] {
        let result = with_fixture_geometry(fixture(id), false, true, |g| {
            query(
                g,
                q,
                &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
            )
        })
        .unwrap();
        assert!(
            matches!(result, SearchResult::Unresolved(Unresolved::Unsupported)),
            "{id}: {result:?}"
        );
    }
}

#[test]
fn admitted_nonfinite_queries_are_unresolved_before_traversal() {
    let mut population = BTreeMap::<&str, usize>::new();
    let mut queries = BTreeMap::<(usize, &str), usize>::new();
    for f in SEARCH.iter().chain(GAPS) {
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            for &bits in NONFINITE_QUERIES {
                let q = bits.map(f64::from_bits);
                let axis = usize::from(q[0].is_finite());
                let invalid = q[axis];
                assert!(!invalid.is_finite() && q[1 - axis].is_finite());
                let kind = if invalid.is_nan() {
                    "nan"
                } else if invalid.is_sign_positive() {
                    "+inf"
                } else {
                    "-inf"
                };
                *queries.entry((axis, kind)).or_default() += 1;
                let result = with_fixture_geometry(fixture(f.id), expanded, padded, |g| {
                    query(
                        g,
                        bits.map(f64::from_bits),
                        &mut crate::geolocation::numeric::Scratch::try_new().unwrap(),
                    )
                })
                .unwrap();
                assert!(
                    matches!(result, SearchResult::Unresolved(Unresolved::NonFinite)),
                    "{} topology {} nonfinite query {bits:x?}: {result:?}",
                    f.id,
                    f.topology
                );
                *population.entry(f.topology).or_default() += 1;
            }
        }
    }
    for tag in ["no_cells", "all_empty", "all_hole", "other"] {
        assert!(
            population.get(tag).copied().unwrap_or(0) > 0,
            "empty nonfinite descriptor population: {tag}"
        );
    }
    for axis in 0..2 {
        for kind in ["nan", "+inf", "-inf"] {
            assert!(
                queries.get(&(axis, kind)).copied().unwrap_or(0) > 0,
                "empty nonfinite query population: {axis}/{kind}"
            );
        }
    }
    println!("Admitted nonfinite query comparisons: {population:?}; queries: {queries:?}");
}

#[test]
fn structural_admission_precedes_query_classification() {
    for id in ["one_column/f64", "search_spent/f64"] {
        with_fixture_geometry(fixture(id), false, false, |mut g| {
            // Inaccessible device metadata tests refusal before any host load.
            g.coordinates = match g.coordinates {
                Coordinates::Dense { mut x, y } => {
                    x.residency = Residency::CudaDevice;
                    Coordinates::Dense { x, y }
                }
                Coordinates::SeparableAxes { mut x, y } => {
                    x.residency = Residency::CudaDevice;
                    Coordinates::SeparableAxes { x, y }
                }
            };
            for &bits in NONFINITE_QUERIES {
                assert!(matches!(
                    query(
                        g,
                        bits.map(f64::from_bits),
                        &mut crate::geolocation::numeric::Scratch::try_new().unwrap()
                    ),
                    Err(crate::Error::Unsupported(_))
                ));
            }
        });
    }
}
