// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{
    utm_forward, utm_inverse, Buffer, BufferMut, Error, Plan, RowStatus, UtmProfile, Validity,
    ValidityMut,
};

fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

#[test]
fn every_zone_and_direction_execute_the_requested_parameters() {
    for south in [false, true] {
        for zone in 1..=60u32 {
            let epsg = if south { 32700 + zone } else { 32600 + zone };
            let lon = -183.0 + 6.0 * zone as f64;
            let lat = if south { -40.0 } else { 40.0 };
            let forward = Plan::from_epsg(4326, epsg, None).unwrap();
            assert_eq!(forward.zone(), zone as u8);
            assert_eq!(forward.south(), south);
            let (x, y, s, _) = forward.transform_slices(&[lon], &[lat], None).unwrap();
            assert_eq!(s, [RowStatus::Ok]);
            let inverse = Plan::from_epsg(epsg, 4326, None).unwrap();
            let (rlon, rlat, s, _) = inverse.transform_slices(&x, &y, None).unwrap();
            assert_eq!(s, [RowStatus::Ok]);
            assert!(
                distance((lon, lat), (rlon[0], rlat[0])) < 1e-10,
                "zone {zone} south={south}"
            );
        }
    }
}

#[test]
fn math_helpers_match_runtime_proj_within_one_micrometre() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    for (zone, south) in [
        (1, false),
        (60, false),
        (1, true),
        (60, true),
        (31, false),
        (31, true),
    ] {
        let epsg = if south { 32700 + zone } else { 32600 + zone };
        let plan = Plan::from_epsg(4326, epsg, None).unwrap();
        let c = -183.0 + 6.0 * zone as f64;
        let lats = if south {
            [-80.0, -40.0, -f64::MIN_POSITIVE]
        } else {
            [0.0, 40.0, 84.0]
        };
        for lat in lats {
            for lon in [c - 3.0, c, c + 3.0] {
                let wrapped = if lon > 180.0 {
                    lon - 360.0
                } else if lon < -180.0 {
                    lon + 360.0
                } else {
                    lon
                };
                let (x, y, s, _) = plan.transform_slices(&[wrapped], &[lat], None).unwrap();
                assert_eq!(s, [RowStatus::Ok]);
                let candidate = utm_forward(profile, wrapped, lat, zone as u8, south).unwrap();
                assert!(
                    distance((x[0], y[0]), candidate) <= 1e-6,
                    "z={zone} south={south} lon={wrapped} lat={lat} error={}",
                    distance((x[0], y[0]), candidate)
                );
                let reference = Plan::from_epsg(epsg, 4326, None)
                    .unwrap()
                    .transform_slices(&x, &y, None)
                    .unwrap();
                assert_eq!(reference.2, [RowStatus::Ok]);
                let inv = utm_inverse(profile, x[0], y[0], zone as u8, south).unwrap();
                let dlon = ((inv.0 - reference.0[0] + 180.0).rem_euclid(360.0) - 180.0)
                    * reference.1[0].to_radians().cos();
                let metres = 6_400_000.0
                    * distance(
                        (dlon.to_radians(), (inv.1 - reference.1[0]).to_radians()),
                        (0.0, 0.0),
                    );
                assert!(metres <= 1e-6, "inverse error {metres}");
            }
        }
    }
}

#[test]
fn classification_precedes_numerical_comparison() {
    let p = Plan::from_epsg(4326, 32631, None).unwrap();
    let x = [3.0, f64::NAN, 3.0, 1e300, 3.0];
    let y = [0.0, 1.0, f64::INFINITY, 0.0, 1.0];
    let valid = [true, true, true, true, false];
    let (ox, oy, status, out_valid) = p.transform_slices(&x, &y, Some(&valid)).unwrap();
    assert_eq!(
        status,
        [
            RowStatus::Ok,
            RowStatus::InvalidInput,
            RowStatus::InvalidInput,
            RowStatus::OutOfDomain,
            RowStatus::NullInput
        ]
    );
    assert_eq!(out_valid, [true, true, true, true, false]);
    assert!(ox[1..].iter().all(|v| v.is_nan()));
    assert!(oy[1..].iter().all(|v| v.is_nan()));
}

#[test]
fn every_non_finite_pair_is_invalid_before_numerics() {
    let p = Plan::from_epsg(4326, 32631, None).unwrap();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for a in [3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for b in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            x.push(a);
            y.push(b);
        }
    }
    let (out_x, out_y, status, _) = p.transform_slices(&x, &y, None).unwrap();
    assert_eq!(status[0], RowStatus::Ok);
    assert!(status[1..]
        .iter()
        .all(|value| *value == RowStatus::InvalidInput));
    assert!(out_x[1..].iter().all(|value| value.is_nan()));
    assert!(out_y[1..].iter().all(|value| value.is_nan()));
}

#[test]
fn false_origins_match_runtime_proj() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    let north = Plan::from_epsg(4326, 32631, None).unwrap();
    let (x, y, s, _) = north.transform_slices(&[3.0], &[0.0], None).unwrap();
    assert_eq!(s, [RowStatus::Ok]);
    let candidate = utm_forward(profile, 3.0, 0.0, 31, false).unwrap();
    assert!(distance((x[0], y[0]), candidate) <= 1e-6);
    let south = Plan::from_epsg(4326, 32731, None).unwrap();
    let (x, y, s, _) = south.transform_slices(&[3.0], &[-0.0], None).unwrap();
    assert_eq!(s, [RowStatus::Ok]);
    let candidate = utm_forward(profile, 3.0, -0.0, 31, true).unwrap();
    assert!(distance((x[0], y[0]), candidate) <= 1e-6);
}

#[test]
fn nominal_latitude_boundary_does_not_limit_execution() {
    let p = Plan::from_epsg(4326, 32631, None).unwrap();
    let below = f64::from_bits(84.0f64.to_bits() - 1);
    let above = f64::from_bits(84.0f64.to_bits() + 1);
    let (_, _, s, _) = p
        .transform_slices(&[0.0, 0.0, 0.0], &[below, 84.0, above], None)
        .unwrap();
    assert_eq!(s, [RowStatus::Ok, RowStatus::Ok, RowStatus::Ok]);
}

#[repr(C)]
struct Pair {
    x: f64,
    y: f64,
}
#[test]
fn positive_stride_aos_and_sliced_bitmaps() {
    let input = [
        Pair { x: 3.0, y: 0.0 },
        Pair { x: 4.0, y: 1.0 },
        Pair { x: 5.0, y: 2.0 },
    ];
    let mut output = [
        Pair { x: -1.0, y: -1.0 },
        Pair { x: -1.0, y: -1.0 },
        Pair { x: -1.0, y: -1.0 },
    ];
    let bits = [0b0001_0100];
    let mut out_bits = [0b1000_0011];
    let mut status = [RowStatus::Ok; 3];
    unsafe {
        Plan::from_epsg(4326, 32631, None)
            .unwrap()
            .transform_host(
                Buffer::from_raw(
                    input.as_ptr().cast(),
                    std::mem::size_of_val(&input),
                    0,
                    16,
                    3,
                )
                .unwrap(),
                Buffer::from_raw(
                    input.as_ptr().cast(),
                    std::mem::size_of_val(&input),
                    8,
                    16,
                    3,
                )
                .unwrap(),
                BufferMut::from_raw(
                    output.as_mut_ptr().cast(),
                    std::mem::size_of_val(&output),
                    0,
                    16,
                    3,
                )
                .unwrap(),
                BufferMut::from_raw(
                    output.as_mut_ptr().cast(),
                    std::mem::size_of_val(&output),
                    8,
                    16,
                    3,
                )
                .unwrap(),
                Some(Validity::new(&bits, 2, 3).unwrap()),
                Some(ValidityMut::new(&mut out_bits, 2, 3).unwrap()),
                &mut status,
                None,
            )
            .unwrap();
    }
    assert_eq!(status, [RowStatus::Ok, RowStatus::NullInput, RowStatus::Ok]);
    assert!(output[1].x.is_nan() && output[1].y.is_nan());
    assert_eq!(out_bits[0], 0b1001_0111);
}

#[test]
fn unsupported_requests_fail_during_planning() {
    for (source, target) in [(4326, 4978), (32631, 4978)] {
        let error = Plan::from_epsg(source, target, None).err().unwrap();
        assert!(
            matches!(error, Error::Unsupported(_)),
            "EPSG:{source} -> EPSG:{target}: {error:?}"
        );
    }
}

/// PROJ chooses among several operations for each point of these pairs, so
/// no one operation returns its answer for every row.
#[test]
fn pairs_proj_transforms_per_point_fail_during_planning() {
    for (source, target) in [
        (4326, 4269),
        (4269, 4326),
        (4211, 4326),
        (4326, 4211),
        (5514, 4326),
        (4326, 5513),
    ] {
        for plan in [
            Plan::from_epsg(source, target, None),
            Plan::from_crs(&format!("EPSG:{source}"), &format!("EPSG:{target}"), None),
        ] {
            let error = plan.err().unwrap();
            assert!(
                matches!(&error, Error::Unsupported(reason)
                    if reason.contains(&format!("EPSG:{source} to EPSG:{target}"))),
                "EPSG:{source} -> EPSG:{target}: {error:?}"
            );
        }
    }
}

#[test]
fn crs_definitions_that_proj_does_not_resolve_are_invalid_crs() {
    for source in [
        "EPSG:999999",
        "EPSG:abc",
        "",
        "not a CRS",
        "urn:ogc:def:coordinateOperation:EPSG::1173",
    ] {
        let error = Plan::from_crs(source, "EPSG:32631", None).err().unwrap();
        assert!(
            matches!(error, Error::InvalidCrs(_)),
            "{source:?}: {error:?}"
        );
        let error = Plan::from_crs("EPSG:4326", source, None).err().unwrap();
        assert!(
            matches!(error, Error::InvalidCrs(_)),
            "{source:?}: {error:?}"
        );
    }
    let error = Plan::from_epsg(999_999, 32631, None).err().unwrap();
    assert!(matches!(error, Error::InvalidCrs(_)), "{error:?}");
}

/// tests/native_error_classes.c checks each spelling against the runtime PROJ.
#[test]
fn crs_definitions_that_proj_accepts_are_not_invalid_crs() {
    for definition in [
        "EPSG:4326+5773",
        "EPSG:32631+5773",
        "EPSG:9989@2020.0",
        "EPSG:7912@2020.0",
        "ITRF2014@2025.0",
        "urn:ogc:def:crs,crs:EPSG::4326,crs:EPSG::5773",
        "+proj=longlat +datum=WGS84",
    ] {
        for plan in [
            Plan::from_crs(definition, "EPSG:32631", None),
            Plan::from_crs("EPSG:4326", definition, None),
        ] {
            assert!(
                !matches!(plan, Err(Error::InvalidCrs(_) | Error::Proj(_))),
                "{definition}: {:?}",
                plan.err()
            );
        }
    }
}

#[test]
fn empty_batch_is_a_valid_noop() {
    let plan = Plan::from_epsg(4326, 32631, None).unwrap();
    let result = plan.transform_slices(&[], &[], None).unwrap();
    assert!(result.0.is_empty() && result.1.is_empty() && result.2.is_empty());
}

#[test]
fn one_plan_serves_concurrent_disjoint_host_calls() {
    let plan = std::sync::Arc::new(Plan::from_epsg(4326, 32631, None).unwrap());
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let plan = plan.clone();
            std::thread::spawn(move || {
                let result = plan
                    .transform_slices(&[3.0, 4.0], &[0.0, 1.0], None)
                    .unwrap();
                assert_eq!(result.2, [RowStatus::Ok, RowStatus::Ok]);
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn widened_math_helpers_match_selected_runtime() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    for zone in 1..=60u8 {
        for south in [false, true] {
            let epsg = if south { 32700 } else { 32600 } + u32::from(zone);
            let c = -183.0 + 6.0 * f64::from(zone);
            let forward = Plan::from_epsg(4326, epsg, None).unwrap();
            for d in [-180.0, -90.0, -70.0, -4.0, 0.0, 4.0, 70.0, 90.0, 180.0] {
                for lat in [-90.0, -80.0, -1.0, 0.0, 1.0, 84.0, 90.0] {
                    let (x, y, status, _) =
                        forward.transform_slices(&[c + d], &[lat], None).unwrap();
                    let actual = utm_forward(profile, c + d, lat, zone, south);
                    assert_eq!(
                        actual.is_some(),
                        status[0] == RowStatus::Ok,
                        "forward {zone} {south} {d} {lat}"
                    );
                    if let Some(actual) = actual {
                        assert!(
                            distance(actual, (x[0], y[0])) <= 1e-6,
                            "forward {zone} {south} {d} {lat}: {}",
                            distance(actual, (x[0], y[0]))
                        );
                    }
                }
            }
            let inverse = Plan::from_epsg(epsg, 4326, None).unwrap();
            for (x, y) in [
                (199980.0, 3100020.0),
                (500000.0, 5e-6),
                (500000.0, -5e-6),
                (-1e7, 1e8),
                (1e7, -1e8),
                (500000.0, 1e300),
            ] {
                let (lon, lat, status, _) = inverse.transform_slices(&[x], &[y], None).unwrap();
                let actual = utm_inverse(profile, x, y, zone, south);
                assert_eq!(actual.is_some(), status[0] == RowStatus::Ok);
                if let Some(actual) = actual {
                    let delta = (actual.0 - lon[0] + 180.0).rem_euclid(360.0) - 180.0;
                    let metres = 6_400_000.0
                        * (delta.to_radians() * lat[0].to_radians().cos())
                            .hypot((actual.1 - lat[0]).to_radians());
                    assert!(metres <= 1e-6, "inverse {zone} {south} {x} {y}: {metres}");
                }
            }
        }
    }
}
