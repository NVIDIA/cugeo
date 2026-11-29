// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host workspace admission measured independently through allocator requests.
use cugeo_raster::geolocation::{
    CoordinateView, Coordinates, GeolocationGrid, InversePlan, Registration,
    RegistrationConvention::PixelCorner,
};
use cugeo_raster::{Crs, Error, Interpolation, PixelStatus};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static REQUESTED: Cell<Option<usize>> = const { Cell::new(None) };
}

struct MeasuredAllocator;

fn record(bytes: usize) {
    let _ = REQUESTED.try_with(|requested| {
        if let Some(n) = requested.get() {
            requested.set(Some(n.checked_add(bytes).unwrap()));
        }
    });
}

unsafe impl GlobalAlloc for MeasuredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: MeasuredAllocator = MeasuredAllocator;

fn measured<T>(run: impl FnOnce() -> T) -> (T, usize) {
    REQUESTED.with(|n| n.set(Some(0)));
    let result = run();
    let bytes = REQUESTED.with(|n| n.replace(None).unwrap());
    (result, bytes)
}

#[test]
fn workspace_accounts_for_all_requested_storage_and_reuses_it() {
    let tiny = f64::from_bits(1);
    let x = [-tiny, 1., 0.5, 1.75];
    let y = [tiny, 0., 1., 1.5];
    let crs = Crs::from_epsg(32631).unwrap();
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
    for method in [Interpolation::Nearest, Interpolation::Bilinear] {
        let plan = InversePlan::new(geometry, method).unwrap();
        let budget = plan.workspace_bytes();
        assert!(matches!(
            plan.create_workspace(budget - 1),
            Err(Error::ResourceLimit(_))
        ));
        let (workspace, storage_requested) = measured(|| plan.create_workspace(budget));
        let mut workspace = workspace.unwrap();
        assert!(storage_requested > 0 && storage_requested <= budget);
        let queries = [[0.8125, 0.625], [10., 10.], [f64::NAN, 0.]];
        let mut coordinates = [[-99.; 2]; 3];
        let mut statuses = [PixelStatus::SourceNodata; 3];
        let (result, requested) = measured(|| {
            for _ in 0..3 {
                plan.map_host(&queries, &mut coordinates, &mut statuses, &mut workspace)?;
                plan.map_host(&[], &mut [], &mut [], &mut workspace)?;
            }
            cugeo_raster::Result::Ok(())
        });
        result.unwrap();
        assert_eq!(requested, 0, "mapping must reuse its admitted workspace");
        assert_eq!(
            statuses,
            [
                PixelStatus::Valid,
                PixelStatus::OutsideSource,
                PixelStatus::CoordinateFailure
            ]
        );
        assert!(coordinates[0].iter().all(|v| (*v - 0.5).abs() <= 2e-10));
        assert!(coordinates[1..].iter().flatten().all(|v| v.is_nan()));
        println!("Host workspace budget={budget} allocator-requested={storage_requested} repeated queries=9");
    }
}
