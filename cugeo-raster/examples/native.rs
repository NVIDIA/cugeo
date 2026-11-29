// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::io::{
    Backend, BackendPolicy, ContainerFormat, Dataset, ImageRole, NativeRasterMut, NativeSampleType,
    ReadBatchCompletion, ReadDestinationSpec, ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult,
    ReadStatus, SampleType, Window,
};
use cugeo_raster::memory::{DataType, RasterView, RasterViewMut};
use cugeo_raster::warp::{AffinePlan, Interpolation, PixelStatus, WarpOptions};
use cugeo_raster::{Error, Result};
use std::mem::{size_of, size_of_val};
use std::path::Path;

const WIDTH: usize = 3;
const HEIGHT: usize = 2;
const BANDS: usize = 3;
const SAMPLE_COUNT: usize = WIDTH * HEIGHT * BANDS;
const EXPECTED: [u16; SAMPLE_COUNT] = [
    809, 555, 335, 816, 554, 329, 815, 556, 341, 803, 555, 330, 801, 550, 331, 791, 543, 333,
];

fn native_bip_u16(values: &mut [u16]) -> Result<NativeRasterMut<'_>> {
    let pixel_stride = BANDS
        .checked_mul(size_of::<u16>())
        .ok_or_else(|| Error::Buffer("example BIP pixel stride overflows".into()))?;
    let row_stride = WIDTH
        .checked_mul(pixel_stride)
        .ok_or_else(|| Error::Buffer("example BIP row stride overflows".into()))?;

    // SAFETY: the mutable slice supplies the exclusive owner, aligned pointer,
    // and complete forward extent for this packed BIP view.
    unsafe {
        NativeRasterMut::from_raw(
            values.as_mut_ptr().cast(),
            size_of_val(values),
            WIDTH,
            HEIGHT,
            BANDS,
            row_stride,
            pixel_stride,
            size_of::<u16>(),
            NativeSampleType::U16,
        )
    }
}

fn run(path: &Path) -> Result<()> {
    let dataset = Dataset::open(path)?;
    let info = dataset.info();
    let image = dataset.image_info(0)?;
    assert_eq!(info.container(), ContainerFormat::ClassicTiff);
    assert_eq!(info.images().len(), 1);
    assert_eq!(image.role(), ImageRole::Base);
    assert_eq!(
        (image.width(), image.height(), image.bands()),
        (1001, 1001, 3)
    );
    assert_eq!(image.sample_type(), SampleType::U16);
    assert_eq!(
        dataset
            .georeference()
            .crs()
            .and_then(cugeo_raster::io::Crs::epsg),
        Some(32631)
    );

    let window = Window::new(10, 20, WIDTH, HEIGHT)?;
    let destination = ReadDestinationSpec::new(
        WIDTH,
        HEIGHT,
        BANDS,
        NativeSampleType::U16,
        WIDTH * BANDS * size_of::<u16>(),
        BANDS * size_of::<u16>(),
        size_of::<u16>(),
        SAMPLE_COUNT * size_of::<u16>(),
    )?;
    let specifications = [
        ReadRequestSpec::new(901, 0, window, destination),
        ReadRequestSpec::new(902, 0, window, destination),
    ];
    let policy = ReadPolicy::default();
    assert_eq!(policy.backend(), BackendPolicy::NativeTiff);
    let batch = dataset.plan_reads(&specifications, policy)?;
    assert_eq!(batch.request_count(), 2);

    let mut first = [0_u16; SAMPLE_COUNT];
    let mut second = [0_u16; SAMPLE_COUNT];
    {
        let mut requests = [
            ReadRequest::new(901, 0, window, native_bip_u16(&mut first)?),
            ReadRequest::new(902, 0, window, native_bip_u16(&mut second)?),
        ];
        let mut results = [ReadResult::default(), ReadResult::default()];
        let receipt = dataset.read_many_into(&batch, &mut requests, &mut results, None)?;
        assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
        assert_eq!(receipt.backend(), Backend::NativeTiff);
        assert_eq!(receipt.completed_requests(), 2);
        assert_eq!(receipt.output_bytes(), 2 * size_of_val(&EXPECTED));
        assert_eq!(receipt.conversion_bytes(), 0);
        assert!(results.iter().all(|result| {
            result.status() == ReadStatus::Completed
                && result.backend() == Backend::NativeTiff
                && result.conversion_bytes() == 0
        }));
    }
    assert_eq!(first, EXPECTED);
    assert_eq!(second, EXPECTED);

    let source = RasterView::bip(&first, WIDTH, HEIGHT, BANDS)?;
    let mut warped = [0_u16; SAMPLE_COUNT];
    let destination = RasterViewMut::bip(&mut warped, WIDTH, HEIGHT, BANDS)?;
    let affine = AffinePlan::new(
        WIDTH,
        HEIGHT,
        WIDTH,
        HEIGHT,
        BANDS,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )?;
    let mut status = [PixelStatus::OutsideSource; WIDTH * HEIGHT];
    affine.warp_host(
        source.into_raster(),
        destination.into_raster_mut(),
        None,
        None,
        &mut status,
        (0, 0),
    )?;
    assert_eq!(warped, EXPECTED);
    assert_eq!(status, [PixelStatus::Valid; WIDTH * HEIGHT]);

    // Host execution is complete before it returns. Dropping these owners
    // synchronously closes the plan's native workers and dataset file handle.
    drop(batch);
    drop(dataset);
    println!("Rust metadata/read-many/affine oracle passed");
    Ok(())
}

fn main() -> Result<()> {
    let mut arguments = std::env::args_os();
    let program = arguments.next().unwrap_or_default();
    let path = arguments.next().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "usage: {} input.tif",
            Path::new(&program).display()
        ))
    })?;
    if arguments.next().is_some() {
        return Err(Error::InvalidArgument(format!(
            "usage: {} input.tif",
            Path::new(&program).display()
        )));
    }
    run(Path::new(&path))
}

#[cfg(test)]
mod tests {
    use super::run;
    use std::path::Path;

    #[test]
    fn sentinel_golden_workflow() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/sentinel2_bgr_10m_1001x1001.tif");
        run(&fixture).unwrap();
    }
}
