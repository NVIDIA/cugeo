// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::fixture;
use cugeo_geometry_cuda::{
    Client, ContextOptions, CursorState, HostGeometry, JobState, LogicalPairing, OperandOrder,
    Provider, Radius, ScalarRadius,
};
fn client() -> Client {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    unsafe { Client::load(path, Provider::CudaCpp) }.unwrap()
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn explicit_pair_occurrences_threshold_copy_and_early_parent_release() {
    let client = client();
    let ctx = client.context(ContextOptions::default()).unwrap();
    let f = fixture::Fixture::new();
    let points = ctx.upload(&f.points()).unwrap();
    let regions = ctx.upload(&f.regions()).unwrap();
    let mut left = vec![2, 0, 2, u64::MAX, 3, 4];
    let mut right = vec![1, 0, 0, 0, 0, 0];
    let mut values = vec![0., 0., 2., -1., -1., 0.];
    let mut validity = vec![1; 6];
    let job = ctx
        .dwithin_pairs_submit(
            &points,
            &regions,
            LogicalPairing::Indexed {
                left: &left,
                right: &right,
            },
            Radius::PerPair {
                values: &values,
                validity: &validity,
            },
        )
        .unwrap();
    left.fill(u64::MAX);
    right.fill(u64::MAX);
    values.fill(-1.);
    validity.fill(0);
    drop(points);
    drop(regions);
    drop(ctx);
    drop(client);
    drop(f);
    assert!(job.wait(None).unwrap());
    assert_eq!(job.state().unwrap(), JobState::Succeeded);
    let result = job.result().unwrap();
    drop(job);
    assert_eq!(
        result.copy_booleans(1024).unwrap(),
        vec![Some(false), Some(true), Some(true), None, None, Some(false)]
    );
    eprintln!("EXECUTED M7 per-occurrence thresholds/maps copied before submit, duplicates/missing maps, strict NULL and early parent release");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn point_point_guard_precedence_zero_domain_and_cursor_reuse() {
    let client = client();
    let ctx = client.context(ContextOptions::default()).unwrap();
    let f = fixture::Fixture::new();
    let points = ctx.upload(&f.points()).unwrap();
    let regions = ctx.upload(&f.regions()).unwrap();
    let mut id = fixture::identity(40);
    id.srid = 3857;
    let other = ctx
        .upload(&HostGeometry::Points {
            coordinates: &f.points,
            states: &f.point_states,
            dimensions: &f.point_dimensions,
            identity: id,
        })
        .unwrap();
    for (radius, code) in [
        (ScalarRadius::new(Some(-1.)), 13),
        (ScalarRadius::new(Some(0.)), 12),
    ] {
        let err = ctx
            .dwithin_pairs(
                &points,
                &other,
                LogicalPairing::Indexed {
                    left: &[0],
                    right: &[0],
                },
                Radius::Scalar(radius),
            )
            .err()
            .unwrap();
        assert_eq!(err.status, code);
        if code == 13 {
            assert_eq!(err.message, "Tolerance cannot be less than zero\n");
        }
    }
    let null = ctx
        .dwithin_pairs(
            &points,
            &other,
            LogicalPairing::Indexed {
                left: &[3, 0],
                right: &[0, 0],
            },
            Radius::PerPair {
                values: &[-1., -1.],
                validity: &[1, 0],
            },
        )
        .unwrap();
    assert_eq!(null.copy_booleans(1024).unwrap(), vec![None, None]);
    let same = ctx
        .dwithin_pairs(
            &points,
            &points,
            LogicalPairing::Aligned,
            Radius::Scalar(ScalarRadius::new(Some(-0.))),
        )
        .unwrap();
    assert_eq!(
        same.copy_booleans(1024).unwrap(),
        vec![Some(true), Some(true), Some(true), None, Some(false)]
    );
    let empty = ctx
        .upload(&HostGeometry::Points {
            coordinates: &[],
            states: &[],
            dimensions: &[],
            identity: fixture::identity(42),
        })
        .unwrap();
    assert!(ctx
        .dwithin_pairs(
            &empty,
            &empty,
            LogicalPairing::BroadcastLeft,
            Radius::Scalar(ScalarRadius::new(None))
        )
        .is_err_and(|e| e.status == 1));
    let zero = ctx
        .dwithin_pairs(
            &empty,
            &empty,
            LogicalPairing::Aligned,
            Radius::Scalar(ScalarRadius::new(Some(-1.))),
        )
        .unwrap();
    assert!(zero.copy_booleans(0).unwrap().is_empty());
    let (index, _) = ctx
        .prepare(&regions, &[0, i64::MAX], &[0, 1], (21, 22))
        .unwrap();
    for order in [OperandOrder::PointRegion, OperandOrder::RegionPoint] {
        for (radius, n) in [(0., 2), (2., 3)] {
            let extent = if order == OperandOrder::PointRegion {
                5
            } else {
                2
            };
            let (mut cursor, _) = ctx
                .dwithin_pair_cursor(
                    &points,
                    &index,
                    order,
                    0..extent,
                    ScalarRadius::new(Some(radius)),
                )
                .unwrap();
            let mut rows = 0;
            while cursor.state().unwrap() != CursorState::Done {
                rows += cursor.next(1).unwrap().copy_pairs(1024).unwrap().left.len();
            }
            assert_eq!(rows, 2 * n as usize);
        }
        let extent = if order == OperandOrder::PointRegion {
            5
        } else {
            2
        };
        let (mut cursor, _) = ctx
            .dwithin_pair_cursor(
                &points,
                &index,
                order,
                0..extent,
                ScalarRadius::new(Some(f64::NAN)),
            )
            .unwrap();
        assert!(cursor
            .next(1)
            .unwrap()
            .copy_pairs(1024)
            .unwrap()
            .left
            .is_empty());
        assert_eq!(cursor.state().unwrap(), CursorState::Done);
    }
    eprintln!("EXECUTED M7 Point/Point, strict NULL→negative→CRS guards, zero domain descriptor validation, cursor reuse/null keys both orders");
}
