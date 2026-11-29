// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::fixture as support;
use cugeo_geometry_cuda::{Client, ContextOptions, OperandOrder, PointRegionOperation, Provider};

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn observes_live_owners_reservations_and_retirement() {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let client = unsafe { Client::load(path, Provider::CudaCpp) }.unwrap();
    let options = ContextOptions {
        owned_device_bytes: 32 << 20,
        host_output_bytes: 4096,
        ..Default::default()
    };
    let context = client.context(options).unwrap();
    let initial = context.memory_info().unwrap();
    assert_eq!((initial.provider, initial.device_ordinal), (1, 0));
    assert_eq!(initial.owned_device_limit, 32 << 20);
    assert_eq!(initial.host_limit, 4096);
    assert_eq!(
        (initial.owned_device_bytes, initial.host_reserved_bytes),
        (0, 0)
    );
    let fixture = support::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[i64::MIN, i64::MAX], &[1, 1], (2, 3))
        .unwrap();
    let input = context.memory_info().unwrap();
    assert!(input.owned_device_bytes > 0);
    let result = context
        .grouped_predicate_counts(
            &points,
            &index,
            PointRegionOperation::Intersects,
            OperandOrder::PointRegion,
        )
        .unwrap();
    let live = context.memory_info().unwrap();
    let result_info = result.info().unwrap();
    // Result pin footprints may overlap live inputs. Context accounting charges
    // each physical page once; creating a result need not allocate another page.
    assert!(result_info.owned_device_bytes > 0);
    assert!(live.owned_device_bytes >= result_info.owned_device_bytes);
    assert!(result_info.host_output_bytes > 0);
    assert!(live.host_reserved_bytes >= result_info.host_output_bytes);
    assert!(live.owned_device_peak_bytes <= live.owned_device_limit);
    assert!(live.host_reserved_peak_bytes <= live.host_limit);
    let mut rows = result.copy_counts(4096).unwrap();
    rows.sort();
    assert_eq!(rows, vec![(Some(i64::MIN), 2), (Some(i64::MAX), 2)]);
    drop(points);
    drop(regions);
    drop(index);
    let retained = context.memory_info().unwrap();
    assert!(
        retained.owned_device_bytes > 0,
        "live result lost its device storage"
    );
    assert!(retained.owned_device_bytes >= result_info.owned_device_bytes);
    assert!(retained.host_reserved_bytes >= result_info.host_output_bytes);
    assert_eq!(
        result.info().unwrap().owned_device_bytes,
        result_info.owned_device_bytes
    );
    let mut retained_rows = result.copy_counts(4096).unwrap();
    retained_rows.sort();
    assert_eq!(retained_rows, rows);
    drop(result);
    let final_info = context.memory_info().unwrap();
    assert_eq!(
        (
            final_info.owned_device_bytes,
            final_info.host_reserved_bytes
        ),
        (0, 0)
    );
    assert_eq!(
        final_info.owned_device_peak_bytes,
        live.owned_device_peak_bytes
    );
    assert_eq!(
        final_info.host_reserved_peak_bytes,
        live.host_reserved_peak_bytes
    );
    eprintln!(
        "EXECUTED installed memory observation: input owned/host={}/{}, live={}/{}, retained={}/{}, result pins/export={}/{}, final={}/{}; exact bag, fixed caps and complete retirement",
        input.owned_device_bytes, input.host_reserved_bytes,
        live.owned_device_bytes, live.host_reserved_bytes,
        retained.owned_device_bytes, retained.host_reserved_bytes,
        result_info.owned_device_bytes, result_info.host_output_bytes,
        final_info.owned_device_bytes, final_info.host_reserved_bytes,
    );
}
