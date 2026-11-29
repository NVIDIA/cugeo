// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a live test compares a fixture case's rows with recorded oracle rows when
//! some columns hold distances, the Rust statement of the distance band of
//! `backends/cuda/contracts/distance-pairs.md`: a distance lies
//! within `2^-45 * S + 2^-510` of the reference's, S the largest finite coordinate
//! magnitude of its pair. A case declares its distance-valued columns and an
//! S that bounds every such pair's; an AVG of distances may also differ by
//! its fold's rounding, `1e-12 * max(1, |expected|)`. Every other cell, and a
//! NULL or non-finite one in any column, compares exactly. Under an ORDER BY,
//! two distinct distances within twice the band of each other may come in
//! either order; equal ones are ordered by the later keys.

use std::cmp::Ordering;

/// A TSV row's cells with Float64 text (`types` tags it `f`) replaced by the
/// hex of its bits; panics unless the row has one cell per character of
/// `types`.
pub fn canonical(line: &str, types: &str) -> Vec<String> {
    let cells: Vec<&str> = line.split('\t').collect();
    assert_eq!(
        cells.len(),
        types.len(),
        "row {line:?} against column types {types:?}"
    );
    cells
        .into_iter()
        .zip(types.chars())
        .map(|(cell, kind)| match (kind, cell.parse::<f64>()) {
            ('f', Ok(value)) => format!("{:016x}", value.to_bits()),
            _ => cell.to_owned(),
        })
        .collect()
}

/// The band's half-width at S `scale`.
fn width(scale: f64) -> f64 {
    scale * 2f64.powi(-45) + 2f64.powi(-510)
}

/// Whether a distance `actual` lies within the band of the reference's `expected`
/// for a pair whose largest finite coordinate magnitude is at most `scale`;
/// a non-finite value agrees only with its own bits.
pub fn within(actual: f64, expected: f64, scale: f64) -> bool {
    actual.to_bits() == expected.to_bits()
        || (actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= width(scale))
}

/// A case's comparison.
pub struct Band {
    /// Columns that hold a distance or a value derived from distances.
    pub distances: Vec<usize>,
    /// The AVGs among `distances`.
    pub averages: Vec<usize>,
    /// S, at least the largest finite coordinate magnitude of each pair
    /// whose distance a column of `distances` holds.
    pub scale: f64,
    /// The ORDER BY key: each column with whether it descends; empty for an
    /// unordered result.
    pub order: Vec<(usize, bool)>,
}

/// The fixture manifest's `field` of a case: a list of column indices.
fn columns(case: &serde_json::Value, field: &str) -> Vec<usize> {
    case[field]
        .as_array()
        .unwrap_or_else(|| panic!("case {} records no {field}", case["name"]))
        .iter()
        .map(|column| usize::try_from(column.as_u64().unwrap()).unwrap())
        .collect()
}

/// The fixture manifest's `order` of a case: `[column, "asc" | "desc"]` keys.
fn order(case: &serde_json::Value) -> Vec<(usize, bool)> {
    let Some(keys) = case.get("order") else {
        return Vec::new();
    };
    keys.as_array()
        .unwrap()
        .iter()
        .map(|key| {
            let column = usize::try_from(key[0].as_u64().unwrap()).unwrap();
            match key[1].as_str() {
                Some("asc") => (column, false),
                Some("desc") => (column, true),
                other => panic!("case {}: order direction {other:?}", case["name"]),
            }
        })
        .collect()
}

/// A Float64 cell of `canonical` as its value.
fn value(cell: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(cell, 16).unwrap())
}

impl Band {
    /// Case `case` of a manifest whose `distance_scale` is `manifest`'s; a
    /// case without `averages` records no AVG, one without `order` no ORDER
    /// BY.
    pub fn of(manifest: &serde_json::Value, case: &serde_json::Value) -> Self {
        let band = Self {
            distances: columns(case, "distances"),
            averages: if case.get("averages").is_some() {
                columns(case, "averages")
            } else {
                Vec::new()
            },
            scale: manifest["distance_scale"]
                .as_f64()
                .expect("the manifest records distance_scale"),
            order: order(case),
        };
        assert!(
            band.scale.is_finite() && band.scale >= 0.0,
            "distance_scale {}",
            band.scale
        );
        assert!(
            band.averages.iter().all(|c| band.distances.contains(c)),
            "case {}: an AVG column that holds no distance",
            case["name"]
        );
        band
    }

    /// The largest difference distance column `column` admits from `expected`.
    fn tolerance(&self, column: usize, expected: f64) -> f64 {
        let fold = if self.averages.contains(&column) {
            1e-12 * expected.abs().max(1.0)
        } else {
            0.0
        };
        width(self.scale) + fold
    }

    /// Whether rows of `canonical` cells agree.
    pub fn rows_match(
        &self,
        actual: &[Vec<String>],
        expected: &[Vec<String>],
        types: &str,
    ) -> bool {
        let close = |column: usize, a: &str, e: &str| match (
            u64::from_str_radix(a, 16),
            u64::from_str_radix(e, 16),
        ) {
            (Ok(a), Ok(e)) => {
                let (a, e) = (f64::from_bits(a), f64::from_bits(e));
                a.is_finite() && e.is_finite() && (a - e).abs() <= self.tolerance(column, e)
            }
            _ => false,
        };
        actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(a, e)| {
                a.len() == e.len()
                    && a.iter().zip(e).zip(types.chars()).enumerate().all(
                        |(column, ((a, e), kind))| {
                            a == e
                                || (kind == 'f'
                                    && self.distances.contains(&column)
                                    && close(column, a, e))
                        },
                    )
            })
    }

    /// Whether row `a` may precede row `b` under `order`, by PostgreSQL's
    /// rules: NULL ranks above every value, NaN above every number, and -0
    /// equals +0. Two distinct finite distances within twice the band of each
    /// other may both be within the band of one reference value, so they tie and
    /// leave the later keys free; equal values go to the next key.
    fn precedes(&self, a: &[String], b: &[String], types: &str) -> bool {
        for &(column, descending) in &self.order {
            let (x, y) = (a[column].as_str(), b[column].as_str());
            let ordering = match (x, y) {
                ("\\N", "\\N") => Ordering::Equal,
                ("\\N", _) => Ordering::Greater,
                (_, "\\N") => Ordering::Less,
                _ => match types.as_bytes()[column] {
                    b'i' => x.parse::<i64>().unwrap().cmp(&y.parse().unwrap()),
                    b'f' => {
                        let (x, y) = (value(x), value(y));
                        if self.distances.contains(&column)
                            && x != y
                            && x.is_finite()
                            && y.is_finite()
                            && (x - y).abs() <= 2.0 * self.tolerance(column, x.abs().max(y.abs()))
                        {
                            return true;
                        }
                        match (x.is_nan(), y.is_nan()) {
                            (false, false) => x.partial_cmp(&y).unwrap(),
                            (nan, _) => nan.cmp(&y.is_nan()),
                        }
                    }
                    kind => panic!("ORDER BY column {column} of type {}", kind as char),
                },
            };
            let ordering = if descending {
                ordering.reverse()
            } else {
                ordering
            };
            if ordering != Ordering::Equal {
                return ordering == Ordering::Less;
            }
        }
        true
    }

    /// Whether `actual` holds `expected`'s rows (`rows_match` after sorting
    /// both) and each of `actual` and `expected` lists its rows in an order
    /// the ORDER BY admits: every row may precede every later one, since ties
    /// within the band do not chain.
    pub fn results_match(
        &self,
        actual: &[Vec<String>],
        expected: &[Vec<String>],
        types: &str,
    ) -> bool {
        let sorted = |rows: &[Vec<String>]| {
            let mut rows = rows.to_vec();
            rows.sort();
            rows
        };
        let ordered = |rows: &[Vec<String>]| {
            rows.iter()
                .enumerate()
                .all(|(i, a)| rows[i + 1..].iter().all(|b| self.precedes(a, b, types)))
        };
        self.rows_match(&sorted(actual), &sorted(expected), types)
            && ordered(actual)
            && ordered(expected)
    }
}

#[cfg(test)]
mod tests {
    use super::{canonical, within, Band};

    fn cells(id: &str, value: f64) -> Vec<Vec<String>> {
        vec![canonical(&format!("{id}\t{value:?}"), "if")]
    }

    fn band(distances: Vec<usize>, averages: Vec<usize>) -> Band {
        Band {
            distances,
            averages,
            scale: 10.0,
            order: Vec::new(),
        }
    }

    /// Rows `(id, distance)`.
    fn ranked(rows: &[(i64, f64)]) -> Vec<Vec<String>> {
        rows.iter()
            .map(|(id, value)| canonical(&format!("{id}\t{value:?}"), "if"))
            .collect()
    }

    #[test]
    fn an_exact_float64_column_refuses_one_ulp() {
        let exact = band(Vec::new(), Vec::new());
        let one = cells("1", 1.0);
        assert!(exact.rows_match(&one, &one, "if"));
        assert!(!exact.rows_match(&cells("1", f64::from_bits(1f64.to_bits() + 1)), &one, "if"));
        assert!(!exact.rows_match(&cells("1", 1.000_000_000_000_5), &one, "if"));
        assert!(!exact.rows_match(&cells("1", -0.0), &cells("1", 0.0), "if"));
    }

    #[test]
    fn a_distance_column_holds_the_band_and_refuses_beyond_it() {
        let distances = band(vec![1], Vec::new());
        let d = 7.280_109_889_280_518;
        let expected = cells("6", d);
        assert!(distances.rows_match(&cells("6", d + 10.0 * 2f64.powi(-46)), &expected, "if"));
        assert!(!distances.rows_match(&cells("6", d + 10.0 * 2f64.powi(-44)), &expected, "if"));
        assert!(!distances.rows_match(&cells("7", d), &expected, "if"));
    }

    #[test]
    fn an_average_adds_its_fold_rounding_only() {
        let averages = band(vec![1], vec![1]);
        let a = 4.5;
        let expected = cells("1", a);
        assert!(averages.rows_match(&cells("1", a + 4e-12), &expected, "if"));
        assert!(!averages.rows_match(&cells("1", a + 6e-12), &expected, "if"));
    }

    #[test]
    fn null_and_non_finite_cells_compare_exactly() {
        let distances = band(vec![1], Vec::new());
        let null = vec![canonical("1\t\\N", "if")];
        assert!(distances.rows_match(&null, &null, "if"));
        assert!(!distances.rows_match(&cells("1", 0.0), &null, "if"));
        assert!(!distances.rows_match(&cells("1", f64::MAX), &cells("1", f64::INFINITY), "if"));
    }

    #[test]
    fn a_scalar_distance_holds_the_band_and_refuses_beyond_it() {
        let d = 7.280_109_889_280_518;
        assert!(within(d + 10.0 * 2f64.powi(-46), d, 10.0));
        assert!(!within(d + 10.0 * 2f64.powi(-44), d, 10.0));
        assert!(within(f64::INFINITY, f64::INFINITY, 10.0));
        assert!(!within(f64::MAX, f64::INFINITY, 10.0));
    }

    #[test]
    fn a_row_whose_cell_count_differs_from_its_types_is_refused() {
        assert_eq!(canonical("1\t2", "if").len(), 2);
        assert!(std::panic::catch_unwind(|| canonical("1\t2\tX", "if")).is_err());
        assert!(std::panic::catch_unwind(|| canonical("1", "if")).is_err());
    }

    #[test]
    fn an_ordered_result_may_swap_distinct_distances_within_twice_the_band_only() {
        let ordered = Band {
            order: vec![(1, true), (0, false)],
            ..band(vec![1], Vec::new())
        };
        let beyond = 10.0 * 2f64.powi(-43);
        let expected = ranked(&[(5, 10.0), (9, 10.0), (1, 0.0)]);
        assert!(ordered.results_match(&expected, &expected, "if"));
        assert!(!ordered.results_match(
            &ranked(&[(9, 10.0), (5, 10.0), (1, 0.0)]),
            &expected,
            "if"
        ));
        let zeros = ranked(&[(1, 0.0), (2, -0.0)]);
        assert!(ordered.results_match(&zeros, &zeros, "if"));
        let zeros = ranked(&[(2, -0.0), (1, 0.0)]);
        assert!(!ordered.results_match(&zeros, &zeros, "if"));
        let close = ranked(&[(5, 10.0), (9, 10.0 + 10.0 * 2f64.powi(-46)), (1, 0.0)]);
        assert!(ordered.results_match(&close, &expected, "if"));
        let apart = ranked(&[(5, 10.0), (9, 10.0 + beyond), (1, 0.0)]);
        let apart_expected = ranked(&[(9, 10.0 + beyond), (5, 10.0), (1, 0.0)]);
        assert!(ordered.results_match(&apart_expected, &apart_expected, "if"));
        assert!(!ordered.results_match(&apart, &apart_expected, "if"));
        assert!(!ordered.results_match(
            &ranked(&[(1, 0.0), (5, 10.0), (9, 10.0)]),
            &expected,
            "if"
        ));
        assert!(!ordered.results_match(
            &expected,
            &ranked(&[(1, 0.0), (5, 10.0), (9, 10.0)]),
            "if"
        ));
        assert!(!ordered.results_match(&ranked(&[(5, 10.0), (1, 0.0)]), &expected, "if"));
    }

    #[test]
    fn a_tie_spans_exactly_twice_the_band_and_does_not_chain() {
        // At S 16 the band is 2^-41 (2^-510 rounds away), so 2^-40 is twice it
        // and an ulp of 10 is 2^-49.
        let ordered = Band {
            scale: 16.0,
            order: vec![(1, true), (0, false)],
            ..band(vec![1], Vec::new())
        };
        let reversed = |rows: &[(i64, f64)]| {
            let rows = ranked(rows);
            let mut swapped = rows.clone();
            swapped.reverse();
            ordered.results_match(&swapped, &rows, "if")
        };
        assert!(reversed(&[(1, 10.0 + 2f64.powi(-40)), (2, 10.0)]));
        assert!(!reversed(&[
            (1, 10.0 + 2f64.powi(-40) + 2f64.powi(-49)),
            (2, 10.0)
        ]));
        let chain = [
            (1, 10.000_000_000_001_364),
            (2, 10.000_000_000_000_682),
            (3, 10.0),
        ];
        assert!(reversed(&chain[..2]));
        assert!(reversed(&chain[1..]));
        assert!(!reversed(&chain));
    }

    #[test]
    fn an_order_ranks_null_first_descending_and_breaks_exact_ties_by_the_next_key() {
        let ordered = Band {
            order: vec![(1, true), (0, false)],
            ..band(Vec::new(), Vec::new())
        };
        let null = canonical("3\t\\N", "if");
        let rows = [
            null.clone(),
            ranked(&[(5, 10.0)]).remove(0),
            ranked(&[(9, 10.0)]).remove(0),
        ];
        assert!(ordered.results_match(&rows, &rows, "if"));
        let swapped = [rows[0].clone(), rows[2].clone(), rows[1].clone()];
        assert!(!ordered.results_match(&swapped, &rows, "if"));
        let last = [rows[1].clone(), rows[2].clone(), null];
        assert!(!ordered.results_match(&last, &rows, "if"));
        let unordered = band(vec![1], Vec::new());
        assert!(unordered.results_match(&last, &rows, "if"));
        let nan = ranked(&[(2, f64::NAN), (1, 1.0)]);
        assert!(ordered.results_match(&nan, &nan, "if"));
        let zeros = ranked(&[(1, -0.0), (2, 0.0)]);
        assert!(ordered.results_match(&zeros, &zeros, "if"));
        let zeros = ranked(&[(2, -0.0), (1, 0.0)]);
        assert!(!ordered.results_match(&zeros, &zeros, "if"));
    }
}
