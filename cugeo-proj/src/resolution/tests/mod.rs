// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn select(
    candidates: &[Candidate],
) -> std::result::Result<(usize, Vec<SkippedCandidate>), RejectionReason> {
    super::select::select(
        candidates,
        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
    )
    .map_err(|failure| match failure {
        crate::proj::crs::preparation::PreparationFailure::Detail(reason) => reason,
        crate::proj::crs::preparation::PreparationFailure::Call(error) => panic!("{error}"),
    })
}
use super::*;
use crate::test_directory::TemporaryDirectory;
use std::fs;

mod pins;
mod resources;
mod selection;

#[test]
fn zero_preparation_cap_refuses_before_owned_resolution_growth() {
    for source in [
        "EPSG:4326",
        "OGC:CRS84",
        "+proj=longlat +datum=WGS84 +type=crs",
    ] {
        let request = ResolutionRequest {
            preparation: Some(crate::PreparationOptions {
                memory_budget_bytes: Some(0),
                retained_input_bytes: 0,
            }),
            source,
            target: "EPSG:3857",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        };
        let (result, allocations) = crate::test_allocations::allocations(|| resolve(&request));
        assert!(matches!(result, Err(Error::ResourceLimit(_))));
        assert_eq!(
            allocations, 0,
            "a zero requested-storage cap admits no owned allocation"
        );
    }
}

#[test]
fn zero_preparation_cap_refuses_before_owned_selected_host_growth() {
    let request = ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:3857",
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    };
    let resolution = resolve(&request).unwrap();
    let (result, allocations) = crate::test_allocations::allocations(|| {
        resolution.prepare_host(
            AxisOrder::AlwaysXy,
            Some(crate::PreparationOptions {
                memory_budget_bytes: Some(0),
                retained_input_bytes: 0,
            }),
        )
    });
    assert!(matches!(result, Err(Error::ResourceLimit(_))));
    assert_eq!(
        allocations, 0,
        "a zero requested-storage cap admits no owned allocation"
    );
}

#[test]
fn zero_preparation_cap_refuses_before_owned_selected_projection_growth() {
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:3857",
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap();
    let (result, allocations) = crate::test_allocations::allocations(|| {
        resolution.prepare_projection(Some(crate::PreparationOptions {
            memory_budget_bytes: Some(0),
            retained_input_bytes: 0,
        }))
    });
    assert!(matches!(result, Err(Error::ResourceLimit(_))));
    assert_eq!(
        allocations, 0,
        "a zero requested-storage cap admits no owned allocation"
    );
}

fn candidate(rank: usize, ballpark: bool, grids: &[(&str, bool)]) -> Candidate {
    Candidate {
        rank,
        name: format!("candidate {rank}"),
        identifier: None,
        definition: String::new(),
        always_xy_definition: String::new(),
        stages: Ok(Vec::new()),
        accuracy_metres: None,
        area_of_use: None,
        ballpark,
        instantiable: grids.iter().all(|(_, available)| *available),
        grids: grids
            .iter()
            .map(|(name, available)| GridRequirement {
                name: (*name).into(),
                available: *available,
                path: None,
            })
            .collect(),
        steps: Vec::new(),
        pieces: Vec::new(),
    }
}

fn grid_directory(label: &str, grids: &[&str]) -> TemporaryDirectory {
    let directory = TemporaryDirectory::new(&format!("resolution-{label}"));
    for grid in grids {
        fs::write(directory.path().join(grid), b"").unwrap();
    }
    directory
}
