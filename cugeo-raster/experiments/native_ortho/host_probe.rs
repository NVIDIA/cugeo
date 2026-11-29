// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{completion, search};
use crate::geolocation::{
    CoordinateView, Coordinates, GeolocationGrid, Registration, RegistrationConvention,
};
use crate::{AffinePlan, Crs, DataType, Interpolation, WarpOptions};
use std::{fs, path::PathBuf, time::Instant};

fn numbers<T: std::str::FromStr>(name: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    std::env::var(name)
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect()
}
fn plane(path: PathBuf, count: usize) -> Vec<f64> {
    let b = fs::read(path).unwrap();
    assert_eq!(&b[..8], b"\x93NUMPY\x01\x00");
    let start = 10 + u16::from_le_bytes(b[8..10].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&b[10..start]).unwrap();
    assert!(header.contains("'<f8'") && header.contains("False"));
    assert_eq!(b.len() - start, count * 8);
    b[start..]
        .chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "on-demand resident host arithmetic diagnostic using an actual retained native query"]
fn native_ortho_host_probe() {
    let root = PathBuf::from(std::env::var_os("CUGEO_HOST_PACKET").unwrap());
    let [sw, sh, gw, gh]: [usize; 4] = numbers("CUGEO_HOST_SHAPE").try_into().unwrap();
    let [ox, oy, sx, sy]: [f64; 4] = numbers("CUGEO_HOST_REG").try_into().unwrap();
    let q: [f64; 2] = numbers("CUGEO_HOST_QUERY").try_into().unwrap();
    let repeats: usize = std::env::var("CUGEO_HOST_REPEATS")
        .unwrap()
        .parse()
        .unwrap();
    assert!(repeats > 0);
    let x = plane(root.join("longitude.npy"), gw * gh);
    let y = plane(root.join("latitude.npy"), gw * gh);
    let crs = Crs::from_epsg(4326).unwrap();
    let convention = if std::env::var("CUGEO_HOST_CENTER").as_deref() == Ok("1") {
        RegistrationConvention::PixelCenter
    } else {
        RegistrationConvention::PixelCorner
    };
    let g = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, gw, gh, gw * 8, 8).unwrap(),
            y: CoordinateView::from_slice(&y, gw, gh, gw * 8, 8).unwrap(),
        },
        sw,
        sh,
        &crs,
        Registration::new([ox, oy], [sx, sy], convention).unwrap(),
        Some(-32768.),
    )
    .unwrap();
    let prepared = search::Prepared::new(g).unwrap();
    let plan = AffinePlan::new(
        sw,
        sh,
        1,
        1,
        1,
        DataType::F32,
        [0., 1., 0., 0., 0., 1.],
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Bilinear,
            source_nodata: Some(0.),
            output_fill: 0.,
        },
    )
    .unwrap();
    let mut search_ns = 0u128;
    let mut complete_ns = 0u128;
    for _ in 0..repeats {
        let t = Instant::now();
        let result = prepared.query(std::hint::black_box(q)).unwrap();
        search_ns += t.elapsed().as_nanos();
        let t = Instant::now();
        let result = completion::complete(result, &plan);
        complete_ns += t.elapsed().as_nanos();
        assert!(matches!(
            std::hint::black_box(&result.state),
            completion::State::Sample(_)
        ));
    }
    println!("HOST_PROBE repeats={repeats} actual_query={q:?} search_ns={search_ns} completion_ns={complete_ns}");
}
