// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn only_grid_rejections_are_missing_resources() {
    let pin = OperationPin::Authority {
        code: "EPSG:1173".into(),
    };
    let missing = [
        RejectionReason::MissingGrids {
            rank: 0,
            name: "a".into(),
            grids: vec!["a.tif".into()],
        },
        RejectionReason::PinnedCandidateUnusable {
            rank: 0,
            name: "a".into(),
            skip: SkipReason::MissingGrids {
                grids: vec!["a.tif".into()],
            },
        },
    ];
    let capability = [
        RejectionReason::NoOperation,
        RejectionReason::OnlyBallpark,
        RejectionReason::NotInstantiable {
            rank: 0,
            name: "a".into(),
        },
        RejectionReason::PinnedCandidateUnusable {
            rank: 0,
            name: "a".into(),
            skip: SkipReason::Ballpark,
        },
        RejectionReason::PinNotFound {
            pin,
            same_name: Vec::new(),
        },
    ];
    assert!(missing.iter().all(RejectionReason::is_missing_resource));
    assert!(!capability.iter().any(RejectionReason::is_missing_resource));
}

#[test]
fn projection_request_resolves_without_resources() {
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:32631",
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap();
    assert_eq!(resolution.selected.rank, 0);
    assert_eq!(resolution.selected.name, "UTM zone 31N");
    assert_eq!(
        resolution.selected.steps[0].operation.as_deref(),
        Some("EPSG:16031")
    );
    assert!(resolution.skipped.is_empty());
    assert!(!resolution.database.epsg_version.is_empty());
}

#[test]
fn grid_search_ignores_proj_default_data_directories() {
    let error = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:4326+5773",
        target: "EPSG:4979",
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap_err();
    assert!(matches!(error, Error::MissingResource(_)), "{error:?}");
    let error = error.to_string();
    assert!(error.contains("us_nga_egm96_15.tif"), "{error}");
    assert!(
        error.contains("no resource directory is configured"),
        "{error}"
    );
}

#[test]
fn global_vertical_request_resolves_with_its_grid() {
    let directory = grid_directory("egm96", &["us_nga_egm96_15.tif"]);
    let resources = ResourceDirectory::new(directory.path()).unwrap();
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:4326+5773",
        target: "EPSG:4979",
        area_of_interest: None,
        resources: Some(&resources),
        pin: None,
        epoch: None,
    })
    .unwrap();
    assert_eq!(resolution.selected.rank, 0);
    assert!(!resolution.selected.ballpark);
    assert_eq!(resolution.selected.grids[0].name, "us_nga_egm96_15.tif");
    assert!(resolution.selected.grids[0].available);
    assert_eq!(
        resolution.selected.grids[0].path.as_deref(),
        Some(resources.path().join("us_nga_egm96_15.tif").as_path())
    );
}

#[test]
fn regional_route_rejects_until_its_grid_is_present() {
    let empty = grid_directory("regional-empty", &[]);
    let resources = ResourceDirectory::new(empty.path()).unwrap();
    let request = ResolutionRequest {
        preparation: None,
        source: "EPSG:6318+5703",
        target: "EPSG:9754",
        area_of_interest: Some(AreaOfInterest::new(-81.0, 26.0, -80.0, 27.0).unwrap()),
        resources: Some(&resources),
        pin: None,
        epoch: Some(EpochChoice::Supplied {
            decimal_year: 2006.0429245276637,
        }),
    };
    let error = resolve(&request).unwrap_err().to_string();
    assert!(error.contains("us_noaa_g2018u0.tif"), "{error}");
    assert!(error.contains("rank 0"), "{error}");

    let populated = grid_directory("regional-geoid18", &["us_noaa_g2018u0.tif"]);
    let resources = ResourceDirectory::new(populated.path()).unwrap();
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        resources: Some(&resources),
        ..request
    })
    .unwrap();
    assert_eq!(resolution.selected.rank, 0);
    for component in [
        "Inverse of NAD83(2011) to NAVD88 height (3)",
        "Inverse of ITRF2014 to NAD83(2011) (1)",
        "Inverse of WGS 84 (G2139) to ITRF2014 (1)",
    ] {
        assert!(
            resolution.selected.name.contains(component),
            "{}",
            resolution.selected.name
        );
    }
    let definition = &resolution.selected.definition;
    for step in [
        "+proj=vgridshift +grids=us_noaa_g2018u0.tif +multiplier=1",
        "+proj=cart +ellps=GRS80",
        "+inv +proj=helmert",
        "+t_epoch=2010",
        "+inv +proj=cart +ellps=WGS84",
    ] {
        assert!(definition.contains(step), "{definition}");
    }
    let stages = resolution.selected.stages.as_ref().unwrap();
    let grid_shift = stages
        .iter()
        .find_map(|stage| match &stage.kind {
            OperationStageKind::VerticalGridShift(shift) => Some(shift),
            _ => None,
        })
        .unwrap();
    assert_eq!(grid_shift.grids[0].name, "us_noaa_g2018u0.tif");
    assert_eq!(grid_shift.multiplier, 1.0);
    let helmert = stages
        .iter()
        .find(|stage| matches!(stage.kind, OperationStageKind::Helmert(_)))
        .unwrap();
    assert!(helmert.inverse);
    assert!(stages
        .iter()
        .all(|stage| !matches!(stage.kind, OperationStageKind::Untyped { .. })));
    assert_eq!(
        resolution.epoch,
        ResolvedEpoch::Supplied {
            decimal_year: 2006.0429245276637
        }
    );

    let error = resolve(&ResolutionRequest {
        preparation: None,
        resources: Some(&resources),
        epoch: None,
        ..request
    })
    .unwrap_err()
    .to_string();
    assert!(error.contains("time-dependent at stages 4"), "{error}");
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        resources: Some(&resources),
        epoch: Some(EpochChoice::ReferenceEpoch),
        ..request
    })
    .unwrap();
    assert_eq!(
        resolution.epoch,
        ResolvedEpoch::ReferenceEpoch {
            decimal_year: 2010.0,
            stage: 4
        }
    );

    let pin = OperationPin::Candidate(CandidatePin::from(&resolution.selected));
    let pinned = resolve(&ResolutionRequest {
        preparation: None,
        resources: Some(&resources),
        pin: Some(&pin),
        ..request
    })
    .unwrap();
    assert_eq!(pinned.selected, resolution.selected);
    assert_eq!(pinned.pin.as_ref(), Some(&pin));

    let OperationPin::Candidate(mut drifted) = pin else {
        unreachable!()
    };
    drifted.definition.push_str(" +step +proj=noop");
    let drifted = OperationPin::Candidate(drifted);
    let error = resolve(&ResolutionRequest {
        preparation: None,
        resources: Some(&resources),
        pin: Some(&drifted),
        ..request
    })
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("candidate rank 0 has the same name but a different definition"),
        "{error}"
    );
}

#[test]
fn resource_directory_must_exist() {
    let parent = TemporaryDirectory::new("resolution-missing");
    let missing = parent.path().join("missing");
    assert!(ResourceDirectory::new(missing).is_err());
}
