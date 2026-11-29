// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone, dependency-free oracle checks for the W2 fixture corpus.
//!
//! These tests intentionally do not call cugeo-raster's compositor. When the public
//! reducer API lands, API agreement tests can consume the same fixture files;
//! this module keeps the committed expectations independently executable.

use std::cmp::Ordering;

const U16_INPUT: &str = include_str!("data/composite/u16_multiband.csv");
const U16_BAND_EXPECTED: &str = include_str!("data/composite/u16_band_expected.csv");
const U16_SELECTION_EXPECTED: &str = include_str!("data/composite/u16_selection_expected.csv");
const U16_MOMENTS_EXPECTED: &str = include_str!("data/composite/u16_moments_expected.csv");
const F32_INPUT: &str = include_str!("data/composite/f32_edges.csv");
const F32_EXPECTED: &str = include_str!("data/composite/f32_expected.csv");
const U8_CONVERSION: &str = include_str!("data/composite/u8_conversion.csv");
const OVERFLOW_EXPECTED: &str = include_str!("data/composite/overflow_expected.csv");

const VALID: u8 = 0;
const NO_OBSERVATIONS: u8 = 1;
const NUMERICAL_FAILURE: u8 = 2;

fn csv_rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .skip(1)
        .map(|line| line.split(',').collect())
}

fn parse<T: std::str::FromStr>(value: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    value.parse().unwrap()
}

#[derive(Clone, Debug)]
struct U16Candidate {
    ordinal: u32,
    scene_id: i64,
    timestamp: i64,
    pixel: usize,
    valid: bool,
    quality: i64,
    qa: i64,
    score: i64,
    view: i64,
    index: i64,
    value: [u64; 3],
}

fn u16_candidates() -> Vec<U16Candidate> {
    csv_rows(U16_INPUT)
        .map(|row| {
            assert_eq!(row.len(), 13);
            U16Candidate {
                ordinal: parse(row[0]),
                scene_id: parse(row[1]),
                timestamp: parse(row[2]),
                pixel: parse(row[3]),
                valid: row[4] == "1",
                quality: parse(row[5]),
                qa: parse(row[6]),
                score: parse(row[7]),
                view: parse(row[8]),
                index: parse(row[9]),
                value: [parse(row[10]), parse(row[11]), parse(row[12])],
            }
        })
        .collect()
}

fn valid_at(candidates: &[U16Candidate], pixel: usize) -> Vec<&U16Candidate> {
    candidates
        .iter()
        .filter(|candidate| candidate.pixel == pixel && candidate.valid)
        .collect()
}

fn status_for(count: usize) -> u8 {
    if count == 0 {
        NO_OBSERVATIONS
    } else {
        VALID
    }
}

fn latest_tie(candidate: &U16Candidate, current: &U16Candidate) -> bool {
    candidate.timestamp > current.timestamp
        || (candidate.timestamp == current.timestamp && candidate.ordinal < current.ordinal)
}

fn earliest_tie(candidate: &U16Candidate, current: &U16Candidate) -> bool {
    candidate.timestamp < current.timestamp
        || (candidate.timestamp == current.timestamp && candidate.ordinal < current.ordinal)
}

fn lex_better(candidate: &U16Candidate, current: &U16Candidate) -> bool {
    candidate.qa < current.qa
        || (candidate.qa == current.qa
            && (candidate.score > current.score
                || (candidate.score == current.score
                    && (candidate.view < current.view
                        || (candidate.view == current.view && latest_tie(candidate, current))))))
}

fn selected_u16<'a>(reducer: &str, observations: &'a [&U16Candidate]) -> Option<&'a U16Candidate> {
    let first = *observations.first()?;
    match reducer {
        "first" => Some(first),
        "last" => observations.last().copied(),
        "argmin_quality" => Some(observations.iter().copied().fold(first, |best, item| {
            if item.quality < best.quality
                || (item.quality == best.quality && earliest_tie(item, best))
            {
                item
            } else {
                best
            }
        })),
        "argmax_quality" => Some(observations.iter().copied().fold(first, |best, item| {
            if item.quality > best.quality
                || (item.quality == best.quality && latest_tie(item, best))
            {
                item
            } else {
                best
            }
        })),
        "lexicographic_best" => Some(observations.iter().copied().fold(first, |best, item| {
            if lex_better(item, best) {
                item
            } else {
                best
            }
        })),
        "max_index" => Some(observations.iter().copied().fold(first, |best, item| {
            if item.index > best.index || (item.index == best.index && latest_tie(item, best)) {
                item
            } else {
                best
            }
        })),
        "quantile_q25" | "median_lower" => {
            let mut ordered = observations.to_vec();
            ordered.sort_by_key(|item| (item.value[0], item.ordinal));
            let rank = if reducer == "quantile_q25" {
                (ordered.len() - 1) / 4
            } else {
                (ordered.len() - 1) / 2
            };
            Some(ordered[rank])
        }
        "medoid" => {
            let mut mean = [0.0; 3];
            for item in observations {
                for (band, component) in mean.iter_mut().enumerate() {
                    *component += item.value[band] as f64;
                }
            }
            for component in &mut mean {
                *component /= observations.len() as f64;
            }
            Some(observations.iter().copied().fold(first, |best, item| {
                let distance = |candidate: &U16Candidate| {
                    (0..3)
                        .map(|band| {
                            let delta = candidate.value[band] as f64 - mean[band];
                            delta * delta
                        })
                        .sum::<f64>()
                };
                let item_distance = distance(item);
                let best_distance = distance(best);
                if item_distance < best_distance
                    || (item_distance == best_distance && item.ordinal < best.ordinal)
                {
                    item
                } else {
                    best
                }
            }))
        }
        unknown => panic!("unknown selection reducer {unknown}"),
    }
}

#[test]
fn u16_fixture_shape_order_and_partial_tile_are_well_formed() {
    let candidates = u16_candidates();
    assert_eq!(candidates.len(), 4 * 6);
    for (row_index, candidate) in candidates.iter().enumerate() {
        assert_eq!(candidate.ordinal as usize, row_index / 6);
        assert_eq!(candidate.pixel, row_index % 6);
    }

    let width = 3usize;
    let height = 2usize;
    let tile_width = 2usize;
    let tile_height = 2usize;
    let mut tiled_pixels = Vec::new();
    let mut partial_width_seen = false;
    for y in (0..height).step_by(tile_height) {
        for x in (0..width).step_by(tile_width) {
            let actual_width = tile_width.min(width - x);
            let actual_height = tile_height.min(height - y);
            partial_width_seen |= actual_width < tile_width;
            for row in y..y + actual_height {
                for column in x..x + actual_width {
                    tiled_pixels.push(row * width + column);
                }
            }
        }
    }
    tiled_pixels.sort_unstable();
    assert_eq!(tiled_pixels, (0..width * height).collect::<Vec<_>>());
    assert!(partial_width_seen);
}

#[test]
fn u16_one_pass_band_reducers_match_independent_expectations() {
    let candidates = u16_candidates();
    for row in csv_rows(U16_BAND_EXPECTED) {
        assert_eq!(row.len(), 7);
        let reducer = row[0];
        let pixel: usize = parse(row[1]);
        let expected_status: u8 = parse(row[2]);
        let expected_count: usize = parse(row[3]);
        let expected = [parse(row[4]), parse(row[5]), parse(row[6])];
        let observations = valid_at(&candidates, pixel);
        assert_eq!(
            observations.len(),
            expected_count,
            "{reducer} pixel {pixel}"
        );
        assert_eq!(status_for(observations.len()), expected_status);

        let actual = if observations.is_empty() {
            [65535; 3]
        } else {
            match reducer {
                "count" => [observations.len() as u64; 3],
                "min" => std::array::from_fn(|band| {
                    observations
                        .iter()
                        .map(|item| item.value[band])
                        .min()
                        .unwrap()
                }),
                "max" => std::array::from_fn(|band| {
                    observations
                        .iter()
                        .map(|item| item.value[band])
                        .max()
                        .unwrap()
                }),
                "sum" => std::array::from_fn(|band| {
                    observations
                        .iter()
                        .try_fold(0u64, |sum, item| sum.checked_add(item.value[band]))
                        .unwrap()
                }),
                unknown => panic!("unknown band reducer {unknown}"),
            }
        };
        assert_eq!(actual, expected, "{reducer} pixel {pixel}");
    }
}

#[test]
fn u16_selection_quantile_and_medoid_match_expected_provenance() {
    let candidates = u16_candidates();
    for row in csv_rows(U16_SELECTION_EXPECTED) {
        assert_eq!(row.len(), 11);
        let reducer = row[0];
        let pixel: usize = parse(row[1]);
        let expected_status: u8 = parse(row[2]);
        let expected_count: usize = parse(row[3]);
        let expected_value = [parse(row[4]), parse(row[5]), parse(row[6])];
        let expected_ordinal: i64 = parse(row[7]);
        let expected_scene_id: i64 = parse(row[8]);
        let expected_timestamp: i64 = parse(row[9]);
        let expected_key: i64 = parse(row[10]);

        let observations = valid_at(&candidates, pixel);
        assert_eq!(
            observations.len(),
            expected_count,
            "{reducer} pixel {pixel}"
        );
        assert_eq!(status_for(observations.len()), expected_status);
        let selection = selected_u16(reducer, &observations);
        if let Some(selection) = selection {
            assert_eq!(selection.value, expected_value, "{reducer} pixel {pixel}");
            assert_eq!(i64::from(selection.ordinal), expected_ordinal);
            assert_eq!(selection.scene_id, expected_scene_id);
            assert_eq!(selection.timestamp, expected_timestamp);
            let actual_key = match reducer {
                "argmin_quality" | "argmax_quality" => selection.quality,
                "max_index" => selection.index,
                "quantile_q25" | "median_lower" => selection.value[0] as i64,
                _ => 0,
            };
            assert_eq!(actual_key, expected_key, "{reducer} pixel {pixel}");
        } else {
            assert_eq!(expected_value, [65535; 3]);
            assert_eq!(
                (expected_ordinal, expected_scene_id, expected_timestamp),
                (-1, -1, -1)
            );
        }
    }
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0)
}

#[test]
fn u16_welford_population_moments_match_expected_outputs() {
    let candidates = u16_candidates();
    for row in csv_rows(U16_MOMENTS_EXPECTED) {
        assert_eq!(row.len(), 12);
        let pixel: usize = parse(row[0]);
        let expected_status: u8 = parse(row[1]);
        let expected_count: usize = parse(row[2]);
        let expected_mean: [f64; 3] = std::array::from_fn(|band| parse(row[3 + band]));
        let expected_variance: [f64; 3] = std::array::from_fn(|band| parse(row[6 + band]));
        let expected_stddev: [f64; 3] = std::array::from_fn(|band| parse(row[9 + band]));
        let observations = valid_at(&candidates, pixel);
        assert_eq!(observations.len(), expected_count);
        assert_eq!(status_for(observations.len()), expected_status);
        if observations.is_empty() {
            assert_eq!(expected_mean, [65535.0; 3]);
            assert_eq!(expected_variance, [65535.0; 3]);
            assert_eq!(expected_stddev, [65535.0; 3]);
            continue;
        }

        let mut mean = [0.0f64; 3];
        let mut m2 = [0.0f64; 3];
        let mut count = 0u32;
        for item in observations {
            count = count.checked_add(1).unwrap();
            for band in 0..3 {
                let value = item.value[band] as f64;
                let delta = value - mean[band];
                mean[band] += delta / f64::from(count);
                let delta2 = value - mean[band];
                m2[band] += delta * delta2;
            }
        }
        let variance: [f64; 3] = std::array::from_fn(|band| m2[band] / f64::from(count));
        let stddev: [f64; 3] = std::array::from_fn(|band| variance[band].sqrt());
        for band in 0..3 {
            assert!(
                close(mean[band], expected_mean[band]),
                "mean pixel {pixel} band {band}"
            );
            assert!(
                close(variance[band], expected_variance[band]),
                "variance pixel {pixel} band {band}: {} != {}",
                variance[band],
                expected_variance[band]
            );
            assert!(close(stddev[band], expected_stddev[band]));
        }
    }
}

#[derive(Clone, Debug)]
struct F32Candidate {
    ordinal: u32,
    scene_id: i64,
    timestamp: i64,
    pixel: usize,
    valid: bool,
    quality: f32,
    index: f32,
    value: f32,
}

fn bits(value: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(value, 16).unwrap())
}

fn f32_candidates() -> Vec<F32Candidate> {
    csv_rows(F32_INPUT)
        .map(|row| {
            assert_eq!(row.len(), 8);
            F32Candidate {
                ordinal: parse(row[0]),
                scene_id: parse(row[1]),
                timestamp: parse(row[2]),
                pixel: parse(row[3]),
                valid: row[4] == "1",
                quality: bits(row[5]),
                index: bits(row[6]),
                value: bits(row[7]),
            }
        })
        .collect()
}

fn latest_f32(candidate: &F32Candidate, current: &F32Candidate) -> bool {
    candidate.timestamp > current.timestamp
        || (candidate.timestamp == current.timestamp && candidate.ordinal < current.ordinal)
}

fn f32_result(reducer: &str, all: &[&F32Candidate]) -> (u8, usize, usize, f32, i64, i64) {
    let masked_valid = all
        .iter()
        .copied()
        .filter(|item| item.valid)
        .collect::<Vec<_>>();
    let required_is_finite = |item: &F32Candidate| {
        item.value.is_finite()
            && match reducer {
                "argmax_quality" => item.quality.is_finite(),
                "max_index" => item.index.is_finite(),
                _ => true,
            }
    };
    let rejected = masked_valid
        .iter()
        .filter(|item| !required_is_finite(item))
        .count();
    if rejected != 0 {
        let accepted_before_failure = masked_valid
            .iter()
            .take_while(|item| required_is_finite(item))
            .count();
        return (
            NUMERICAL_FAILURE,
            accepted_before_failure,
            rejected,
            f32::from_bits(0x7fc0_0000),
            -1,
            -1,
        );
    }
    let eligible = masked_valid
        .iter()
        .copied()
        .filter(|item| required_is_finite(item))
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return (NO_OBSERVATIONS, 0, 0, f32::from_bits(0x7fc0_0000), -1, -1);
    }

    let first = eligible[0];
    let selected = match reducer {
        "first" => Some(first),
        "last" => eligible.last().copied(),
        "min" => Some(eligible.iter().copied().fold(first, |best, item| {
            if item.value < best.value {
                item
            } else {
                best
            }
        })),
        "max" => Some(eligible.iter().copied().fold(first, |best, item| {
            if item.value > best.value {
                item
            } else {
                best
            }
        })),
        "argmax_quality" => Some(eligible.iter().copied().fold(first, |best, item| {
            if item.quality > best.quality
                || (item.quality == best.quality && latest_f32(item, best))
            {
                item
            } else {
                best
            }
        })),
        "max_index" => Some(eligible.iter().copied().fold(first, |best, item| {
            if item.index > best.index || (item.index == best.index && latest_f32(item, best)) {
                item
            } else {
                best
            }
        })),
        "median_lower" => {
            let mut ordered = eligible.clone();
            ordered.sort_by(|left, right| {
                left.value
                    .partial_cmp(&right.value)
                    .unwrap_or(Ordering::Equal)
                    .then(left.ordinal.cmp(&right.ordinal))
            });
            Some(ordered[(ordered.len() - 1) / 2])
        }
        "medoid" => {
            let mean = eligible
                .iter()
                .map(|item| f64::from(item.value))
                .sum::<f64>()
                / eligible.len() as f64;
            Some(eligible.iter().copied().fold(first, |best, item| {
                let item_distance = (f64::from(item.value) - mean).powi(2);
                let best_distance = (f64::from(best.value) - mean).powi(2);
                if item_distance < best_distance
                    || (item_distance == best_distance && item.ordinal < best.ordinal)
                {
                    item
                } else {
                    best
                }
            }))
        }
        "sum" | "mean" | "variance" | "stddev" => None,
        unknown => panic!("unknown Float32 reducer {unknown}"),
    };

    if let Some(item) = selected {
        return (
            VALID,
            eligible.len(),
            rejected,
            item.value,
            i64::from(item.ordinal),
            item.scene_id,
        );
    }

    let mut count = 0u32;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut sum = 0.0f64;
    for item in eligible {
        let value = f64::from(item.value);
        sum += value;
        count += 1;
        let delta = value - mean;
        mean += delta / f64::from(count);
        m2 += delta * (value - mean);
    }
    let variance = m2 / f64::from(count);
    let value = match reducer {
        "sum" => sum,
        "mean" => mean,
        "variance" => variance,
        "stddev" => variance.sqrt(),
        _ => unreachable!(),
    } as f32;
    assert!(value.is_finite());
    (VALID, count as usize, rejected, value, -1, -1)
}

#[test]
fn f32_nan_infinity_and_signed_zero_follow_numeric_policy() {
    let candidates = f32_candidates();
    assert_eq!(candidates.len(), 16);
    for row in csv_rows(F32_EXPECTED) {
        assert_eq!(row.len(), 8);
        let reducer = row[0];
        let pixel: usize = parse(row[1]);
        let expected_status: u8 = parse(row[2]);
        let expected_count: usize = parse(row[3]);
        let expected_rejected: usize = parse(row[4]);
        let expected_bits = u32::from_str_radix(row[5], 16).unwrap();
        let expected_ordinal: i64 = parse(row[6]);
        let expected_scene_id: i64 = parse(row[7]);
        let observations = candidates
            .iter()
            .filter(|item| item.pixel == pixel)
            .collect::<Vec<_>>();
        let (status, count, rejected, value, ordinal, scene_id) =
            f32_result(reducer, &observations);
        assert_eq!(status, expected_status, "{reducer} pixel {pixel}");
        assert_eq!(count, expected_count, "{reducer} pixel {pixel}");
        assert_eq!(rejected, expected_rejected, "{reducer} pixel {pixel}");
        assert_eq!(value.to_bits(), expected_bits, "{reducer} pixel {pixel}");
        assert_eq!(ordinal, expected_ordinal, "{reducer} pixel {pixel}");
        assert_eq!(scene_id, expected_scene_id, "{reducer} pixel {pixel}");
    }
}

fn ties_to_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor
    } else if fraction > 0.5 || (floor as u64) % 2 == 1 {
        floor + 1.0
    } else {
        floor
    }
}

#[test]
fn u8_finalization_clamps_and_rounds_ties_to_even() {
    for row in csv_rows(U8_CONVERSION) {
        assert_eq!(row.len(), 6);
        let name = row[0];
        let values = row[1].split('|').map(parse::<u8>).collect::<Vec<_>>();
        let sum = values
            .iter()
            .try_fold(0u64, |sum, value| sum.checked_add(u64::from(*value)))
            .unwrap();
        let mean = sum as f64 / values.len() as f64;
        assert_eq!(sum, parse(row[2]), "{name}");
        assert_eq!(mean, parse(row[3]), "{name}");
        let final_sum = ties_to_even(sum as f64).clamp(0.0, 255.0) as u8;
        let final_mean = ties_to_even(mean).clamp(0.0, 255.0) as u8;
        assert_eq!(final_sum, parse(row[4]), "{name}");
        assert_eq!(final_mean, parse(row[5]), "{name}");
    }
}

#[test]
fn checked_integer_state_transitions_never_wrap() {
    for row in csv_rows(OVERFLOW_EXPECTED) {
        assert_eq!(row.len(), 7);
        let name = row[0];
        let initial_sum: u64 = parse(row[1]);
        let initial_count: u32 = parse(row[2]);
        let candidate: u64 = parse(row[3]);
        let expected_status: u8 = parse(row[4]);
        let expected_sum: u64 = parse(row[5]);
        let expected_count: u32 = parse(row[6]);
        let transition = initial_sum
            .checked_add(candidate)
            .zip(initial_count.checked_add(1));
        let (status, sum, count) = match transition {
            Some((sum, count)) => (VALID, sum, count),
            None => (NUMERICAL_FAILURE, 0, 0),
        };
        assert_eq!(status, expected_status, "{name}");
        assert_eq!(sum, expected_sum, "{name}");
        assert_eq!(count, expected_count, "{name}");
    }
}
