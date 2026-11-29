// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier native CUDA metadata, byte queries and feature-off refusal.
use cugeo_raster::geolocation::{
    CoordinateView, Coordinates, CudaPlan, GeolocationGrid, Registration, RegistrationConvention,
};
use cugeo_raster::warp::{InvalidOutputPolicy, NodataPolicy};
use cugeo_raster::{Crs, DataType, Error, GeoGrid, Interpolation, WarpOptions};

#[test]
fn native_metadata_workspace_query_and_feature_off_stub() {
    let crs = Crs::from_epsg(4326).unwrap();
    let x = [0_f32, 2.];
    let y = [0_f64, 2.];
    let geometry = GeolocationGrid::new(
        Coordinates::SeparableAxes {
            x: CoordinateView::from_slice(&x, 2, 1, 8, 4).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 1, 16, 8).unwrap(),
        },
        4,
        4,
        &crs,
        Registration::new([0.; 2], [2.; 2], RegistrationConvention::PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    for nodata_policy in [NodataPolicy::AnyBand, NodataPolicy::AllBands] {
        let options = WarpOptions {
            interpolation: Interpolation::Bilinear,
            nodata_policy,
            invalid_output_policy: InvalidOutputPolicy::Fill,
            source_nodata: None,
            output_fill: 0.,
        };
        let plan = CudaPlan::new(
            geometry,
            GeoGrid::new(2, 2, [0., 1., 0., 0., 0., 1.]).unwrap(),
            "EPSG:4326",
            1,
            DataType::F32,
            options,
            None,
        )
        .unwrap();
        assert!(plan.host_memory().unwrap().is_none());
        let bounded = |budget| {
            CudaPlan::new(
                geometry,
                GeoGrid::new(2, 2, [0., 1., 0., 0., 0., 1.]).unwrap(),
                "EPSG:4326",
                1,
                DataType::F32,
                options,
                Some((budget, 8192)),
            )
        };
        let admitted = bounded(1 << 20).unwrap();
        let memory = admitted.host_memory().unwrap().unwrap();
        assert_eq!(memory.retained_input_bytes, 8192);
        assert!(memory.retained_bytes > memory.control_bytes);
        assert!(memory.known_peak_bytes >= memory.retained_bytes + memory.retained_input_bytes);
        assert!(memory.known_peak_bytes <= memory.budget_bytes);
        assert!(matches!(
            bounded(memory.retained_bytes + 8192 - 1),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            plan.minimum_workspace_bytes(0),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            plan.minimum_workspace_bytes(5),
            Err(Error::InvalidArgument(_))
        ));
        let minimum = plan.minimum_workspace_bytes(4).unwrap();
        assert!(minimum > plan.minimum_workspace_bytes(1).unwrap());
        #[cfg(not(feature = "cuda"))]
        {
            assert!(!CudaPlan::is_available());
            assert!(
                matches!(plan.prepare(0, 4, minimum, 1), Err(Error::Unsupported(_))),
                "feature-off refuses before touching CUDA"
            );
        }
    }
}
