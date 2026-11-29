// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn nad27_request(pin: Option<&OperationPin>) -> ResolutionRequest<'_> {
    ResolutionRequest {
        preparation: None,
        source: "EPSG:4267",
        target: "EPSG:4326",
        area_of_interest: None,
        resources: None,
        pin,
        epoch: None,
    }
}

#[test]
fn an_area_of_interest_where_proj_picks_one_other_candidate_selects_it() {
    let request = |area_of_interest| ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:4269",
        area_of_interest: Some(area_of_interest),
        resources: None,
        pin: None,
        epoch: None,
    };
    let islands = AreaOfInterest::new(-160.0, 24.0, -155.0, 25.5).unwrap();
    let all = candidates(&request(islands)).unwrap();
    let (first, _) = select(&all).unwrap();
    assert_eq!(all[first].name, "Inverse of NAD83 to WGS 84 (1)");
    assert_eq!(
        resolve(&request(islands)).unwrap().selected.name,
        "Inverse of NAD83 to WGS 84 (3)"
    );
    let mainland = AreaOfInterest::new(-125.0, 24.0, -66.0, 50.0).unwrap();
    assert_eq!(
        resolve(&request(mainland)).unwrap().selected.name,
        "Inverse of NAD83 to WGS 84 (1)"
    );
    let everywhere = resolve(&ResolutionRequest {
        preparation: None,
        area_of_interest: None,
        ..request(islands)
    })
    .unwrap();
    let names: Vec<&str> = everywhere
        .row_choice
        .as_ref()
        .expect("PROJ picks per point")
        .candidates
        .iter()
        .map(|candidate| candidate.name.as_str())
        .collect();
    assert!(
        names.contains(&"Inverse of NAD83 to WGS 84 (1)"),
        "{names:?}"
    );
    assert!(
        names.contains(&"Inverse of NAD83 to WGS 84 (3)"),
        "{names:?}"
    );
}

#[test]
fn authority_pin_selects_a_lower_ranked_identified_candidate() {
    let all = candidates(&nad27_request(None)).unwrap();
    let (first, _) = select(&all).unwrap();
    assert_ne!(all[first].identifier.as_deref(), Some("EPSG:1173"));
    let pin = OperationPin::Authority {
        code: "EPSG:1173".into(),
    };
    let pinned = resolve(&nad27_request(Some(&pin))).unwrap();
    assert_eq!(pinned.selected.identifier.as_deref(), Some("EPSG:1173"));
    assert_eq!(pinned.selected.name, "NAD27 to WGS 84 (4)");
    assert!(pinned.selected.rank > all[first].rank);
    assert!(pinned.skipped.is_empty());
    assert_eq!(pinned.epoch, ResolvedEpoch::NotRequired);
}

#[test]
fn an_unpinned_request_runs_the_regional_candidates_proj_picks_per_point() {
    let resolution = resolve(&nad27_request(None)).unwrap();
    let choice = resolution
        .row_choice
        .as_ref()
        .expect("PROJ picks per point");
    assert!(
        choice
            .candidates
            .iter()
            .any(|candidate| candidate.name == "NAD27 to WGS 84 (4)"),
        "{:?}",
        choice.candidates
    );
}

#[test]
fn authority_pin_matches_only_an_exact_identifier() {
    let all = candidates(&nad27_request(None)).unwrap();
    let derived = all
        .iter()
        .find_map(|candidate| {
            candidate
                .identifier
                .as_deref()
                .and_then(|code| code.strip_prefix("DERIVED_FROM(EPSG):"))
        })
        .unwrap();
    for code in [format!("EPSG:{derived}"), "EPSG:0".into()] {
        let pin = OperationPin::Authority { code };
        let error = resolve(&nad27_request(Some(&pin))).unwrap_err().to_string();
        assert!(
            error.contains("no candidate matches the pinned operation"),
            "{error}"
        );
    }
}

#[test]
fn pinned_candidate_still_requires_its_grids() {
    let all = candidates(&nad27_request(None)).unwrap();
    let gridded = all
        .iter()
        .find(|candidate| !candidate.ballpark && !candidate.grids.is_empty())
        .unwrap();
    let pin = OperationPin::Candidate(CandidatePin::from(gridded));
    let error = resolve(&nad27_request(Some(&pin))).unwrap_err().to_string();
    assert!(
        error.contains(&format!("the pinned candidate (rank {})", gridded.rank)),
        "{error}"
    );
    assert!(error.contains(&gridded.grids[0].name), "{error}");
}

#[test]
fn a_two_dimensional_pair_pinned_to_an_absent_grid_fails_at_creation() {
    for (source, target) in [
        ("EPSG:26918", "EPSG:4326"),
        ("EPSG:4326", "EPSG:2263"),
        ("EPSG:28355", "EPSG:7855"),
    ] {
        let request = |pin| ResolutionRequest {
            preparation: None,
            source,
            target,
            area_of_interest: None,
            resources: None,
            pin,
            epoch: None,
        };
        let all = candidates(&request(None)).unwrap();
        let gridded = all
            .iter()
            .find(|candidate| !candidate.ballpark && !candidate.grids.is_empty())
            .unwrap();
        let pin = OperationPin::Candidate(CandidatePin::from(gridded));
        let error = resolve(&request(Some(&pin))).unwrap_err();
        assert!(matches!(error, Error::MissingResource(_)), "{error}");
        assert!(
            error.to_string().contains(&gridded.grids[0].name),
            "{source} -> {target}: {error}"
        );
    }
}

#[test]
fn supplied_epoch_must_be_finite() {
    let request = ResolutionRequest {
        preparation: None,
        epoch: Some(EpochChoice::Supplied {
            decimal_year: f64::NAN,
        }),
        ..nad27_request(None)
    };
    assert!(matches!(resolve(&request), Err(Error::InvalidArgument(_))));
}
