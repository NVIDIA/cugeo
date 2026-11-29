// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::{Layout, LayoutClass, RasterView, RasterViewMut, Residency};
use cugeo_raster::{AffinePlan, DataType, Interpolation, PixelStatus, WarpOptions};

#[test]
fn safe_views_bridge_to_the_compatible_affine_api() {
    let source_pixels = [1_u16, 11, 2, 12, 3, 13, 4, 14];
    let mut destination_pixels = [0_u16; 8];
    let source = RasterView::bip(&source_pixels, 2, 2, 2).unwrap();
    let destination = RasterViewMut::bip(&mut destination_pixels, 2, 2, 2).unwrap();

    assert_eq!(source.layout(), Layout::TightlyPackedBip);
    assert_eq!(source.layout_class(), Some(LayoutClass::Bip));
    assert_eq!(destination.residency(), Residency::Host);

    let plan = AffinePlan::new(
        2,
        2,
        2,
        2,
        2,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap();
    let mut status = [PixelStatus::OutsideSource; 4];
    plan.warp_host(
        source.into_raster(),
        destination.into_raster_mut(),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();

    assert_eq!(destination_pixels, source_pixels);
    assert_eq!(status, [PixelStatus::Valid; 4]);
}

#[test]
fn public_layout_classifier_covers_tight_pitched_and_general_views() {
    let cases = [
        ((18, 6, 2), Layout::TightlyPackedBip, Some(LayoutClass::Bip)),
        ((24, 6, 2), Layout::PitchedBip, Some(LayoutClass::Bip)),
        ((18, 2, 6), Layout::TightlyPackedBil, Some(LayoutClass::Bil)),
        ((28, 2, 8), Layout::PitchedBil, Some(LayoutClass::Bil)),
        ((6, 2, 12), Layout::TightlyPackedBsq, Some(LayoutClass::Bsq)),
        ((8, 2, 20), Layout::PitchedBsq, Some(LayoutClass::Bsq)),
        (
            (32, 8, 2),
            Layout::GeneralStrided,
            Some(LayoutClass::GeneralStrided),
        ),
    ];
    for ((row, pixel, band), expected, class) in cases {
        let layout = Layout::classify(3, 2, 3, row, pixel, band, DataType::U16).unwrap();
        assert_eq!(layout, expected);
        assert_eq!(layout.class(), class);
    }

    let one_band = Layout::classify(3, 2, 1, 6, 2, 998, DataType::U16).unwrap();
    assert_eq!(one_band, Layout::SingleBandPacked);
    assert_eq!(one_band.class(), None);
    assert_eq!(one_band.to_string(), "single-band-packed");
}

#[test]
fn mutable_views_accept_exactly_injective_interleaved_spans() {
    let mut accepted = [0_u8; 10];
    let view = unsafe { RasterViewMut::new(&mut accepted, 2, 2, 2, 2, 3, 4) }.unwrap();
    assert_eq!(view.layout(), Layout::GeneralStrided);
}
