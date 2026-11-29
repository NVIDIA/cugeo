// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier rectangle queries. Domain expectations use regular chart and
//! singularity-preimage models; independent coordinate rows are checked natively.

use cugeo_proj::{
    resolve, AreaOfInterest, AxisOrder, Buffer, BufferMut, Error, Executor, HostTransform,
    Resolution, ResolutionRequest, RowStatus,
};

fn selected(source: &str, target: &str) -> Resolution {
    resolve(&ResolutionRequest {
        preparation: None,
        source,
        target,
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap()
}

fn unsupported(result: cugeo_proj::Result<()>) {
    assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
}

fn identity_rows(host: &mut HostTransform) {
    let x = [3.0, 4.0, 4.0, 3.0];
    let y = [45.0, 45.0, 46.0, 46.0];
    let (mut ox, mut oy) = ([f64::NAN; 4], [f64::NAN; 4]);
    let mut status = [RowStatus::NumericalFailure; 4];
    host.transform(
        vec![Buffer::contiguous(&x), Buffer::contiguous(&y)],
        vec![
            BufferMut::contiguous(&mut ox),
            BufferMut::contiguous(&mut oy),
        ],
        None,
        None,
        &mut status,
        None,
    )
    .unwrap();
    assert_eq!(ox, x);
    assert_eq!(oy, y);
    assert_eq!(status, [RowStatus::Ok; 4]);
}

#[test]
fn identity_uses_the_selected_executor_and_keeps_its_lifetime() {
    let mut resolution = selected("EPSG:4326", "EPSG:4326");
    assert_eq!(
        resolution.executor(AxisOrder::AlwaysXy, None).unwrap().0,
        Executor::Route
    );
    assert!(matches!(
        resolution.prepare_projection(None),
        Err(Error::Unsupported(_))
    ));
    let mut host = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    identity_rows(&mut host);
    resolution.selected.always_xy_definition = "+proj=unavailable".into();
    resolution.source = "not a CRS".into();
    drop(resolution);
    for bounds in [
        [3.0, 45.0, 4.0, 46.0],
        [3.0, 45.0, 3.0, 46.0],
        [3.0, 45.0, 4.0, 45.0],
        [3.0, 45.0, 3.0, 45.0],
        [-180.0, -89.0, 180.0, 89.0],
        [-0.0, -0.0, 0.0, f64::from_bits(1)],
        [0.0, -0.0, -0.0, 0.0],
    ] {
        host.certify_rectangle(bounds).unwrap();
    }
    unsupported(host.certify_rectangle([3.0, 45.0, 4.0, 90.0]));
    identity_rows(&mut host);
}

#[test]
fn inverse_owns_the_original_selection_after_source_release() {
    for options in [
        None,
        Some(cugeo_proj::PreparationOptions {
            memory_budget_bytes: Some(8 * 1024 * 1024),
            retained_input_bytes: 97,
        }),
    ] {
        let mut resolution = selected("EPSG:4326", "EPSG:4326");
        let host = resolution
            .prepare_host(AxisOrder::AlwaysXy, options)
            .unwrap();
        resolution.selected.always_xy_definition = "+proj=affine +s11=2".into();
        resolution.source_crs.projjson = serde_json::Value::Null;
        drop(resolution);
        let mut inverse = host.prepare_inverse(options).unwrap();
        let facts = inverse.memory_info();
        if options.is_some() {
            assert!(facts.requested_peak_bytes.unwrap() <= 8 * 1024 * 1024);
            assert!(facts.external_retained_bytes.unwrap() > 0);
        } else {
            assert_eq!(facts.requested_peak_bytes, None);
            assert_eq!(facts.external_retained_bytes, None);
        }
        drop(host);
        identity_rows(&mut inverse);
        inverse.certify_rectangle([3.0, 45.0, 4.0, 46.0]).unwrap();
        let mut forward = inverse.prepare_inverse(options).unwrap();
        drop(inverse);
        identity_rows(&mut forward);
        forward.certify_rectangle([3.0, 45.0, 4.0, 46.0]).unwrap();
    }
}

#[test]
fn derived_hosts_execute_independently_with_worker_clones() {
    let host = selected("EPSG:4326", "EPSG:32631")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap();
    let inverses = [
        host.prepare_inverse(None).unwrap(),
        host.prepare_inverse(None).unwrap(),
    ];
    drop(host);
    let workers: Vec<_> = inverses
        .into_iter()
        .map(|mut inverse| {
            std::thread::spawn(move || {
                let rows = 32768;
                let x = vec![500000.0; rows];
                let y = vec![0.0; rows];
                let (mut ox, mut oy) = (vec![f64::NAN; rows], vec![f64::NAN; rows]);
                let mut status = vec![RowStatus::NumericalFailure; rows];
                inverse
                    .transform(
                        vec![Buffer::contiguous(&x), Buffer::contiguous(&y)],
                        vec![
                            BufferMut::contiguous(&mut ox),
                            BufferMut::contiguous(&mut oy),
                        ],
                        None,
                        None,
                        &mut status,
                        None,
                    )
                    .unwrap();
                for ((x, y), status) in ox.into_iter().zip(oy).zip(status) {
                    assert_eq!(status, RowStatus::Ok);
                    assert!((x - 3.0).abs().to_radians() * 6_400_000.0 <= 1e-6);
                    assert!(y.abs().to_radians() * 6_400_000.0 <= 1e-6);
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn unsupported_inverse_meanings_are_refused_before_execution() {
    for definition in [
        "+proj=affine +s11=2",
        "+proj=cart +ellps=WGS84",
        "+proj=pipeline +step +proj=push +v_3 +step +proj=pop +v_3",
        "+proj=pipeline +step +proj=axisswap +order=3,2,1",
    ] {
        let mut resolution = selected("EPSG:4326", "EPSG:4326");
        resolution.selected.always_xy_definition = definition.into();
        let host = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
        assert!(matches!(
            host.prepare_inverse(None),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(host.dimensions(), 2);
    }
    let host = selected("EPSG:4979", "EPSG:4979")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap();
    assert!(matches!(
        host.prepare_inverse(None),
        Err(Error::Unsupported(_))
    ));
    let rows = selected("EPSG:4326", "EPSG:5514");
    assert!(rows.row_choice.is_some());
    let host = rows.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    assert!(matches!(
        host.prepare_inverse(None),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn native_axes_and_declared_angular_units_determine_the_chart() {
    let geographic = selected("EPSG:4326", "EPSG:4326");
    let native = geographic.prepare_host(AxisOrder::Native, None).unwrap();
    native
        .certify_rectangle([45.0, 120.0, 46.0, 121.0])
        .unwrap();
    unsupported(native.certify_rectangle([120.0, 45.0, 121.0, 46.0]));
    let xy = geographic.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    xy.certify_rectangle([120.0, 45.0, 121.0, 46.0]).unwrap();
    for bounds in [
        [179.0, 0.0, 181.0, 1.0],
        [-181.0, 0.0, -179.0, 1.0],
        [3.0, 89.0, 4.0, 91.0],
        [3.0, -90.0, 4.0, -89.0],
    ] {
        unsupported(xy.certify_rectangle(bounds));
    }
    // EPSG:4807 declares latitude/longitude in grads, with a Paris prime meridian.
    let grads = selected("EPSG:4807", "EPSG:4807")
        .prepare_host(AxisOrder::Native, None)
        .unwrap();
    grads.certify_rectangle([98.0, 190.0, 99.0, 195.0]).unwrap();
    unsupported(grads.certify_rectangle([99.0, 190.0, 101.0, 195.0]));
    let plane = selected("EPSG:32631", "EPSG:32631")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap();
    plane
        .certify_rectangle([-f64::MAX, -f64::MAX, f64::MAX, f64::MAX])
        .unwrap();
}

#[test]
fn malformed_bounds_and_incompatible_dimensions_are_invalid() {
    let host = selected("EPSG:4326", "EPSG:4326")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap();
    for axis in 0..4 {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bounds = [3.0, 45.0, 4.0, 46.0];
            bounds[axis] = value;
            assert!(matches!(
                host.certify_rectangle(bounds),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
    for bounds in [[4.0, 45.0, 3.0, 46.0], [3.0, 46.0, 4.0, 45.0]] {
        assert!(matches!(
            host.certify_rectangle(bounds),
            Err(Error::InvalidArgument(_))
        ));
    }
    let host = selected("EPSG:4979", "EPSG:4979")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap();
    assert!(matches!(
        host.certify_rectangle([3.0, 45.0, 4.0, 46.0]),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn selection_regions_cover_the_interior_and_unproved_stages_fail_closed() {
    let mut resolution = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:4326",
        target: "EPSG:4269",
        area_of_interest: Some(AreaOfInterest::new(-120.0, 25.0, -70.0, 50.0).unwrap()),
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap();
    let region = &mut resolution.pick_region.as_mut().unwrap().always_xy;
    let template = region.boxes[0];
    region.boxes = [
        [0.0, 0.0, 1.0, 3.0],
        [2.0, 0.0, 3.0, 3.0],
        [0.0, 0.0, 3.0, 1.0],
        [0.0, 2.0, 3.0, 3.0],
    ]
    .map(|[min_x, min_y, max_x, max_y]| {
        let mut area = template;
        (area.min_x, area.min_y, area.max_x, area.max_y) = (min_x, min_y, max_x, max_y);
        area
    })
    .to_vec();
    let host = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    host.certify_rectangle([0.0, 0.0, 1.0, 3.0]).unwrap();
    unsupported(host.certify_rectangle([0.0, 0.0, 3.0, 3.0]));
    unsupported(host.certify_rectangle([1.5, 1.5, 1.5, 1.5]));
    for (source, target, bounds) in [
        (
            "EPSG:32631",
            "EPSG:4326",
            [400000.0, 9900000.0, 600000.0, 10100000.0],
        ),
        ("EPSG:4326", "EPSG:3857", [1.0, 89.0, 4.0, 91.0]),
        ("EPSG:4326", "EPSG:4269", [-160.0, 20.0, -50.0, 60.0]),
    ] {
        unsupported(
            selected(source, target)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap()
                .certify_rectangle(bounds),
        );
    }
    let mut unknown = selected("EPSG:4326", "EPSG:4326");
    unknown.selected.always_xy_definition = "+proj=affine +s11=2".into();
    unsupported(
        unknown
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle([1.0, 2.0, 3.0, 4.0]),
    );
}

#[test]
fn regular_utm_charts_cover_every_zone_hemisphere_direction_and_axis_order() {
    for zone in 1..=60 {
        let centre = -183.0 + 6.0 * f64::from(zone);
        for south in [false, true] {
            let crs = format!("EPSG:{}", if south { 32700 + zone } else { 32600 + zone });
            let latitude = if south { [-54.0, -36.0] } else { [36.0, 54.0] };
            let forward = selected("EPSG:4326", &crs);
            let inverse = selected(&crs, "EPSG:4326");
            for order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
                let bounds = if order == AxisOrder::AlwaysXy {
                    [centre - 2.0, latitude[0], centre + 2.0, latitude[1]]
                } else {
                    [latitude[0], centre - 2.0, latitude[1], centre + 2.0]
                };
                forward
                    .prepare_host(order, None)
                    .unwrap()
                    .certify_rectangle(bounds)
                    .unwrap();
                let derived_inverse = forward
                    .prepare_host(order, None)
                    .unwrap()
                    .prepare_inverse(None)
                    .unwrap();
                let derived_forward = inverse
                    .prepare_host(order, None)
                    .unwrap()
                    .prepare_inverse(None)
                    .unwrap();
                derived_forward.certify_rectangle(bounds).unwrap();
                let host = inverse.prepare_host(order, None).unwrap();
                for bounds in [
                    [400000.0, 4000000.0, 600000.0, 6000000.0],
                    [500000.0, 5000000.0, 500000.0, 5000000.0],
                    [500000.0, 4000000.0, 500000.0, 6000000.0],
                    [400000.0, 5000000.0, 600000.0, 5000000.0],
                ] {
                    host.certify_rectangle(bounds).unwrap();
                    derived_inverse.certify_rectangle(bounds).unwrap();
                }
            }
        }
    }
}

#[test]
fn equivalent_definitions_and_projected_units_keep_the_same_chart_proof() {
    selected("EPSG:32731", "EPSG:4326")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap()
        .certify_rectangle([400000.0, 9900000.0, 600000.0, 10100000.0])
        .unwrap();
    let mut resolution = selected("EPSG:32631", "EPSG:4326");
    let retained = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    resolution.selected.always_xy_definition = "+proj=unavailable".into();
    resolution.source = "not a CRS".into();
    drop(resolution);
    retained
        .certify_rectangle([400000.0, 4000000.0, 600000.0, 6000000.0])
        .unwrap();
    for crs in [
        "EPSG:32717",
        "+proj=utm +zone=17 +south +datum=WGS84 +units=m +type=crs",
    ] {
        selected(crs, "OGC:CRS84")
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle([350000.0, 4200000.0, 540000.0, 6100000.0])
            .unwrap();
    }
    let feet = "+proj=utm +zone=17 +datum=WGS84 +units=ft +type=crs";
    selected(feet, "EPSG:4326")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap()
        .certify_rectangle([
            400000.0 / 0.3048,
            4000000.0 / 0.3048,
            600000.0 / 0.3048,
            6000000.0 / 0.3048,
        ])
        .unwrap();
}

#[test]
fn inverse_certifies_closed_border_trials_without_a_surrounding_rectangle() {
    for (source, target, [xmin, ymax, sx, sy]) in [
        ("EPSG:4326", "EPSG:4326", [1.0, 54.0, 0.1, 0.2]),
        (
            "EPSG:4326",
            "EPSG:32631",
            [400000.0, 6000000.0, 10000.0, 50000.0],
        ),
        (
            "EPSG:4326",
            "EPSG:32731",
            [400000.0, 6000000.0, 10000.0, 50000.0],
        ),
        ("EPSG:32631", "EPSG:4326", [1.0, 54.0, 0.1, 0.2]),
        ("EPSG:32731", "EPSG:4326", [1.0, -36.0, 0.1, 0.2]),
        (
            "EPSG:4326",
            "EPSG:3857",
            [100000.0, 6000000.0, 10000.0, 50000.0],
        ),
        ("EPSG:3857", "EPSG:4326", [1.0, 54.0, 0.1, 0.2]),
    ] {
        let inverse = selected(source, target)
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .prepare_inverse(None)
            .unwrap();
        for remainder in [0.0, 0.001, 0.01, 0.1, 1.0] {
            let x = xmin + 10.0 * (sx - sx * remainder / 10.0);
            let y = ymax - 20.0 * (sy - sy * remainder / 20.0);
            for bounds in [
                [x, ymax - 20.0 * sy, x, ymax],
                [xmin, y, xmin + 10.0 * sx, y],
                [x, y, x, y],
            ] {
                inverse.certify_rectangle(bounds).unwrap();
            }
        }
    }
}

#[test]
fn web_mercator_and_compositions_require_every_intermediate_domain() {
    for (source, target, bounds) in [
        ("EPSG:4326", "EPSG:3857", [1.0, 36.0, 5.0, 80.0]),
        (
            "EPSG:3857",
            "EPSG:4326",
            [100000.0, 4000000.0, 600000.0, 15000000.0],
        ),
        (
            "EPSG:32631",
            "EPSG:3857",
            [400000.0, 4000000.0, 600000.0, 6000000.0],
        ),
    ] {
        selected(source, target)
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle(bounds)
            .unwrap();
        if target == "EPSG:3857" && source == "EPSG:4326" {
            let inverse = selected(source, target)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap()
                .prepare_inverse(None)
                .unwrap();
            for line in [
                [500000.0, 4000000.0, 500000.0, 6000000.0],
                [100000.0, 4000000.0, 600000.0, 4000000.0],
                [100000.0, 4000000.0, 100000.0, 4000000.0],
            ] {
                inverse.certify_rectangle(line).unwrap();
            }
        } else if source == "EPSG:3857" {
            selected(source, target)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap()
                .prepare_inverse(None)
                .unwrap()
                .certify_rectangle([1.0, 36.0, 5.0, 36.0])
                .unwrap();
        }
    }
    let polar = [490000.0, 9000000.0, 510000.0, 9500000.0];
    selected("EPSG:32631", "EPSG:4326")
        .prepare_host(AxisOrder::AlwaysXy, None)
        .unwrap()
        .certify_rectangle(polar)
        .unwrap();
    unsupported(
        selected("EPSG:32631", "EPSG:3857")
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle(polar),
    );
    unsupported(
        selected("EPSG:4326", "EPSG:3857")
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle([1.0, 86.0, 5.0, 87.0]),
    );
    unsupported(
        selected("EPSG:3857", "EPSG:4326")
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle([100000.0, 21000000.0, 600000.0, 22000000.0]),
    );
}

#[test]
fn poles_backside_and_longitude_seams_are_not_sample_certificates() {
    for (source, target, bounds) in [
        (
            "EPSG:32731",
            "EPSG:4326",
            [400000.0, -100000.0, 600000.0, 100000.0],
        ),
        (
            "EPSG:32660",
            "EPSG:4326",
            [500000.0, 7000000.0, 650000.0, 8000000.0],
        ),
        (
            "EPSG:32760",
            "EPSG:4326",
            [500000.0, 2000000.0, 650000.0, 3000000.0],
        ),
        (
            "EPSG:32631",
            "EPSG:4326",
            [400000.0, 9900000.0, 600000.0, 10100000.0],
        ),
        (
            "EPSG:32631",
            "EPSG:4326",
            [400000.0, 19000000.0, 600000.0, 21000000.0],
        ),
        (
            "EPSG:32660",
            "EPSG:4326",
            [500000.0, 4000000.0, 1000000.0, 6000000.0],
        ),
        (
            "EPSG:32631",
            "EPSG:4326",
            [-20000000.0, -20000000.0, 20000000.0, 20000000.0],
        ),
        ("EPSG:4326", "EPSG:32631", [92.0, -1.0, 94.0, 1.0]),
        ("EPSG:4326", "EPSG:32631", [2.0, 89.0, 4.0, 91.0]),
        ("EPSG:4326", "EPSG:32631", [362.0, 36.0, 364.0, 54.0]),
    ] {
        unsupported(
            selected(source, target)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap()
                .certify_rectangle(bounds),
        );
    }
}
