// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier native inverse coordinates consumed by the public host sampler.

use cugeo_raster::geolocation::{
    CoordinateView, Coordinates, GeolocationGrid, InversePlan, Registration,
    RegistrationConvention::{PixelCenter, PixelCorner},
};
use cugeo_raster::warp::{InvalidOutputPolicy, NodataPolicy, PixelStatus};
use cugeo_raster::{AffinePlan, Crs, DataType, Interpolation, Raster, RasterMut, WarpOptions};
use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn sample(
    coordinate: [f64; 2],
    interpolation: Interpolation,
    source: &[f32],
    shape: [usize; 2],
) -> f32 {
    let mut destination = [f32::NAN];
    let plan = AffinePlan::new(
        shape[0],
        shape[1],
        1,
        1,
        1,
        DataType::F32,
        [coordinate[0] - 0.5, 1., 0., coordinate[1] - 0.5, 0., 1.],
        WarpOptions {
            interpolation,
            nodata_policy: NodataPolicy::AnyBand,
            invalid_output_policy: InvalidOutputPolicy::Fill,
            source_nodata: None,
            output_fill: 0.,
        },
    )
    .unwrap();
    let mut status = [PixelStatus::CoordinateFailure];
    // SAFETY: the separate typed arrays span the declared packed samples and
    // remain borrowed through synchronous sampling.
    unsafe {
        plan.warp_host(
            Raster::from_raw(
                source.as_ptr().cast(),
                std::mem::size_of_val(source),
                shape[0],
                shape[1],
                1,
                shape[0] * 4,
                4,
                4,
                DataType::F32,
            )
            .unwrap(),
            RasterMut::from_raw(
                destination.as_mut_ptr().cast(),
                4,
                1,
                1,
                1,
                4,
                4,
                4,
                DataType::F32,
            )
            .unwrap(),
            None,
            None,
            &mut status,
            (0, 0),
        )
        .unwrap();
    }
    assert_eq!(status, [PixelStatus::Valid]);
    destination[0]
}

fn exact_cases(cases: &[Value]) -> Vec<Value> {
    let mut child = Command::new("uv")
        .args([
            "run",
            "--no-sync",
            "python",
            "-c",
            include_str!("geolocation_materialization_oracle.py"),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(serde_json::to_string(&cases).unwrap().as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "independent oracle: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(expected.len(), cases.len(), "missing oracle comparisons");
    assert!(!expected.is_empty(), "empty native-to-sampler comparisons");
    expected
}

#[test]
fn singleton_certificate_controls_public_sample() {
    let d = 2_f64.powi(-27);
    let x = [1., -1., 0.5, -0.5];
    let y = [0., 3., 3. * d, 3. * (1. + d)];
    let crs = Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
        },
        2,
        2,
        &crs,
        Registration::new([0.; 2], [1.; 2], PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    let plan = InversePlan::new(geometry, Interpolation::Bilinear).unwrap();
    let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
    let mut coordinate = [[f64::NAN; 2]];
    let mut status = [PixelStatus::CoordinateFailure];
    plan.map_host(
        &[[-d, 1.5 + 6. * d]],
        &mut coordinate,
        &mut status,
        &mut workspace,
    )
    .unwrap();
    assert_eq!(status, [PixelStatus::Valid]);
    println!(
        "native coordinate {:?}, public Float32 sample {}",
        coordinate[0],
        sample(
            coordinate[0],
            Interpolation::Bilinear,
            &[0., 0., 100., 100.],
            [2, 2]
        )
    );
    // Eliminating u from Y gives X=-d*(v-2)^2. The roots v=1,3
    // leave only (1/2+d,1) in the closed physical square [0,2]^2.
    assert_eq!(
        sample(
            coordinate[0],
            Interpolation::Bilinear,
            &[0., 0., 100., 100.],
            [2, 2]
        ),
        50.
    );
    assert!((coordinate[0][1] - 1.).abs() <= f64::EPSILON);
}

#[test]
fn exact_encoded_roots_bound_native_to_public_sampling() {
    let mut cases = Vec::new();
    for exponent in [20, 24, 27, 28] {
        let d = 2_f64.powi(-exponent);
        for flip in [false, true] {
            for transpose in [false, true] {
                for center in [false, true] {
                    for reversed in [false, true] {
                        let base = [[1., 0.], [-1., 3.], [0.5, 3. * d], [-0.5, 3. * (1. + d)]];
                        let nodes: [[f64; 2]; 4] = std::array::from_fn(|n| {
                            let (mut u, mut v) = (n % 2, n / 2);
                            if transpose {
                                std::mem::swap(&mut u, &mut v);
                            }
                            if flip {
                                u = 1 - u;
                            }
                            base[u + 2 * v]
                        });
                        let step = if reversed { [-1_f64; 2] } else { [1_f64; 2] };
                        let offset = step.map(
                            |s| if reversed { 2. } else { 0. } - if center { 0.5 * s } else { 0. },
                        );
                        let pixels: [f32; 4] = if transpose {
                            [0., 100., 0., 100.]
                        } else {
                            [0., 0., 100., 100.]
                        };
                        let query = [-d, 1.5 + 6. * d];
                        cases.push(json!({ "nodes": nodes.map(|p| p.map(f64::to_bits)),
                            "query": query.map(f64::to_bits),
                            "offset": offset.map(f64::to_bits), "step": step.map(f64::to_bits),
                            "center": center, "pixels": pixels.map(|v| f64::from(v).to_bits()),
                            "label": format!("d=2^-{exponent},flip={flip},transpose={transpose},center={center},reversed={reversed}") }));
                    }
                }
            }
        }
    }
    let expected = exact_cases(&cases);
    let crs = Crs::from_epsg(4326).unwrap();
    let mut comparisons = 0;
    for (case, expected) in cases.iter().zip(expected) {
        let decode = |v: &Value| f64::from_bits(v.as_u64().unwrap());
        let nodes: [[f64; 2]; 4] =
            std::array::from_fn(|i| std::array::from_fn(|k| decode(&case["nodes"][i][k])));
        let (x, y) = (nodes.map(|p| p[0]), nodes.map(|p| p[1]));
        let geometry = GeolocationGrid::new(
            Coordinates::Dense {
                x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
                y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
            },
            2,
            2,
            &crs,
            Registration::new(
                std::array::from_fn(|k| decode(&case["offset"][k])),
                std::array::from_fn(|k| decode(&case["step"][k])),
                if case["center"].as_bool().unwrap() {
                    PixelCenter
                } else {
                    PixelCorner
                },
            )
            .unwrap(),
            None,
        )
        .unwrap();
        for (i, interpolation) in [Interpolation::Nearest, Interpolation::Bilinear]
            .into_iter()
            .enumerate()
        {
            let plan = InversePlan::new(geometry, interpolation).unwrap();
            let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
            let mut coordinate = [[f64::NAN; 2]];
            let mut status = [PixelStatus::CoordinateFailure];
            plan.map_host(
                &[std::array::from_fn(|k| decode(&case["query"][k]))],
                &mut coordinate,
                &mut status,
                &mut workspace,
            )
            .unwrap();
            assert_eq!(
                status,
                [PixelStatus::Valid],
                "{} {interpolation:?}",
                case["label"]
            );
            for k in 0..2 {
                let exact = expected["point"][k].as_f64().unwrap();
                let lo = expected["coordinates"][k][0].as_f64().unwrap();
                let hi = expected["coordinates"][k][1].as_f64().unwrap();
                assert!(
                    lo <= coordinate[0][k] && coordinate[0][k] <= hi,
                    "{} axis{k} {:?} vs {exact}",
                    case["label"],
                    coordinate[0]
                );
            }
            let pixels: [f32; 4] = std::array::from_fn(|k| decode(&case["pixels"][k]) as f32);
            let value = f64::from(sample(coordinate[0], interpolation, &pixels, [2, 2]));
            let (lo, hi) = (
                expected["samples"][i][0].as_f64().unwrap(),
                expected["samples"][i][1].as_f64().unwrap(),
            );
            assert!(
                lo <= value && value <= hi,
                "{} {interpolation:?}: sample {value} outside [{lo},{hi}]",
                case["label"]
            );
            comparisons += 1;
        }
    }
    println!("Exact encoded native-to-public-sampler comparisons: {comparisons}");
}

#[test]
fn exact_interior_node_materializes_the_registered_source_point() {
    let x = [
        0x4028516872b020c5u64,
        0x402856872b020c4a,
        0x40285ba5e353f7cf,
        0x4028516872b020c5,
        0x402856872b020c4b,
        0x40285ba5e353f7ce,
        0x4028516872b020c4,
        0x402856872b020c4a,
        0x40285ba5e353f7cf,
    ]
    .map(f64::from_bits);
    let y = [
        0x4046c5604189374cu64,
        0x4046c5604189374c,
        0x4046c5604189374c,
        0x4046c4189374bc6b,
        0x4046c4189bd8383b,
        0x4046c418a43bb40c,
        0x4046c2d0e5604189,
        0x4046c2d0f627392a,
        0x4046c2d106ee30ca,
    ]
    .map(f64::from_bits);
    let nodes: [[u64; 2]; 9] = std::array::from_fn(|n| [x[n].to_bits(), y[n].to_bits()]);
    let query = [x[4], y[4]];
    let expected = exact_cases(&[json!({"nodes": nodes, "query": query.map(f64::to_bits),
        "node_shape": [3,3], "source_shape": [40,40], "offset": ([0u64;2]),
        "step": ([10_f64.to_bits();2]), "center":true, "roots_only":true})]);
    // The queried interior node is registered at 10*(1+1/2) on each axis.
    let exact = [10_f64 * (1. + 0.5); 2];
    assert_eq!(expected[0]["kind"], "finite");
    assert_eq!(expected[0]["points"], json!([exact]));
    let crs = Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 3, 3, 24, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 3, 3, 24, 8).unwrap(),
        },
        40,
        40,
        &crs,
        Registration::new([0.; 2], [10.; 2], PixelCenter).unwrap(),
        None,
    )
    .unwrap();
    let pixels: Vec<f32> = (0..40).flat_map(|row| [row as f32 * 100.; 40]).collect();
    let observed = [Interpolation::Nearest, Interpolation::Bilinear].map(|interpolation| {
        let plan = InversePlan::new(geometry, interpolation).unwrap();
        let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
        let mut coordinates = [[f64::NAN; 2]];
        let mut status = [PixelStatus::CoordinateFailure];
        plan.map_host(&[query], &mut coordinates, &mut status, &mut workspace)
            .unwrap();
        assert_eq!(status, [PixelStatus::Valid]);
        let sampled = sample(coordinates[0], interpolation, &pixels, [40, 40]);
        println!(
            "Interior node {interpolation:?}: {:?}, public Float32 sample {sampled}",
            coordinates[0]
        );
        let expected_sample = if interpolation == Interpolation::Nearest {
            exact[1].floor() * 100.
        } else {
            (exact[1] - 0.5) * 100.
        };
        (coordinates[0], f64::from(sampled), expected_sample)
    });
    for (coordinate, sampled, expected_sample) in observed {
        assert_eq!(coordinate, exact);
        assert_eq!(sampled, expected_sample);
    }
}

#[test]
fn zero_recovery_declines_do_not_become_absence() {
    let cases = [
        (
            [[0_f64, 0.], [1., 0.], [0., 0.], [1., 1.]],
            [0.5, 0.],
            2,
            "finite",
            json!([[1., 0.]]),
        ),
        (
            [[0_f64, 0.], [0., 0.], [0., 0.], [1., 1.]],
            [0.5, 1.],
            1,
            "absent",
            json!([]),
        ),
    ];
    let inputs: Vec<_> = cases
        .iter()
        .map(|(nodes, query, _, _, _)| {
            json!({
        "nodes":nodes.map(|p|p.map(f64::to_bits)), "query":query.map(f64::to_bits),
        "source_shape":[4,4],"offset":([0u64;2]),"step":([2_f64.to_bits();2]),
        "center":false,"roots_only":true})
        })
        .collect();
    let expected = exact_cases(&inputs);
    let crs = Crs::from_epsg(4326).unwrap();
    let mut observed = Vec::new();
    for ((nodes, query, degree, kind, points), expected) in cases.iter().zip(expected) {
        assert_eq!(expected["degree"], *degree);
        assert_eq!(expected["kind"], *kind);
        assert_eq!(expected["points"], *points);
        let (x, y) = (nodes.map(|p| p[0]), nodes.map(|p| p[1]));
        let geometry = GeolocationGrid::new(
            Coordinates::Dense {
                x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
                y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
            },
            4,
            4,
            &crs,
            Registration::new([0.; 2], [2.; 2], PixelCorner).unwrap(),
            None,
        )
        .unwrap();
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let plan = InversePlan::new(geometry, interpolation).unwrap();
            let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
            let mut coordinates = [[0.; 2]];
            let mut status = [PixelStatus::Valid];
            plan.map_host(&[*query], &mut coordinates, &mut status, &mut workspace)
                .unwrap();
            println!(
                "Degree {degree} zero recovery {interpolation:?}: {:?}",
                status[0]
            );
            observed.push((status[0], coordinates[0]));
        }
    }
    for (status, coordinate) in observed {
        assert_eq!(status, PixelStatus::CoordinateFailure);
        assert!(coordinate.iter().all(|v| v.is_nan()));
    }
}
