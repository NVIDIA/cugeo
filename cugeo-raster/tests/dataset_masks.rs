// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::io::{Dataset, NativeRasterMut, NativeSampleType};
use cugeo_raster::{Error, Interpolation, RasterExtent, ReadGeometryRequest};

include!("data/dataset_masks/native.rs");

#[test]
fn gdal_source_masks_flags_and_dataset_combination() {
    let mut compared = 0;
    for case in MASK_CASES {
        compared += 1;
        let source =
            Dataset::open(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case.path))
                .unwrap();
        let sources = source.mask_sources(0).unwrap();
        assert_eq!(
            sources.iter().map(|s| s.flags).collect::<Vec<_>>(),
            case.flags,
            "{}",
            case.path
        );
        let geometry = ReadGeometryRequest {
            window: [0.0, 0.0, case.width as f64, case.height as f64],
            image: RasterExtent::new(case.width, case.height).unwrap(),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let plan = source
            .as_raster_source()
            .plan_masks(0, geometry, Interpolation::Nearest, None, false, 1 << 26)
            .unwrap();
        for band in 0..case.bands {
            let storage = plan.storage(band).unwrap();
            assert!(storage
                .dataset_info()
                .image(plan.sources()[band].storage_image)
                .is_some());
        }
        for dataset in [false, true] {
            let bands = if dataset { 1 } else { case.bands };
            let mut bytes = vec![93; bands * case.height * case.width * 2];
            let mut output = unsafe {
                NativeRasterMut::from_raw(
                    bytes.as_mut_ptr(),
                    bytes.len(),
                    case.width,
                    case.height,
                    bands,
                    case.width * 2,
                    2,
                    case.width * case.height * 2,
                    NativeSampleType::U8,
                )
                .unwrap()
            };
            assert!(matches!(
                source.read_masks_into(
                    0,
                    geometry,
                    Interpolation::Nearest,
                    None,
                    dataset,
                    &mut output,
                    1,
                ),
                Err(Error::ResourceLimit(_))
            ));
            assert!(matches!(
                unsafe {
                    NativeRasterMut::from_raw(
                        bytes.as_mut_ptr(),
                        0,
                        case.width,
                        case.height,
                        bands,
                        case.width * 2,
                        2,
                        case.width * case.height * 2,
                        NativeSampleType::U8,
                    )
                },
                Err(Error::Buffer(_))
            ));
            assert!(bytes.iter().all(|&value| value == 93));
            source
                .read_masks_into(
                    0,
                    geometry,
                    Interpolation::Nearest,
                    None,
                    dataset,
                    &mut output,
                    1 << 26,
                )
                .unwrap();
            let expected = if dataset { case.dataset } else { case.masks };
            assert_eq!(expected.len(), bands * case.height * case.width);
            assert_eq!(
                bytes.iter().step_by(2).copied().collect::<Vec<_>>(),
                expected,
                "{}",
                case.path
            );
            assert!(bytes.iter().skip(1).step_by(2).all(|&value| value == 93));
        }
    }
    assert_ne!(compared, 0);
}
