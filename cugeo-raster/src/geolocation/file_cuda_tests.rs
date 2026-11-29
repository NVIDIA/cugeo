// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    CudaPlan, DeviceGeometry, FileWarp, Geometry, HostGeometry, HostMap, MemoryResource,
    PixelWindow, PreparedGeometry, Result, WorkingMemory,
};
use crate::codec_test_support::{DeviceAllocation, TestStream};
use crate::{
    ColorInterpretation, NativeRaster, NativeSampleType, RasterWriteDriver, RasterWritePlan,
    RasterWriteProfile, WriteBandMetadata,
};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

extern "C" {
    fn cugeo_raster_cuda_pack_status_impl(
        status: *const u8,
        bits: *mut u8,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        output_width: usize,
        stream: usize,
    ) -> i32;
}

#[test]
#[ignore = "requires admitted CUDA hardware; partial file validity"]
fn partial_bitmap_rectangles_preserve_other_bits() {
    // pixel-contract.md: preserve every bit outside the submitted rectangle,
    // including bitmap padding and bytes shared by adjacent destination rows.
    let stream = TestStream::non_blocking();
    let mut compared = 0;
    for width in [1, 2, 3, 7, 8, 9, 15, 16, 17] {
        let height = 5;
        let count = width * height;
        let status: Vec<u8> = (0..count).map(|i| (i % 4) as u8).collect();
        let device_status = DeviceAllocation::new(count);
        let device_bits = DeviceAllocation::new(count.div_ceil(8));
        crate::cuda::cuda_copy_async(
            device_status.pointer,
            status.as_ptr().cast(),
            count,
            1,
            stream.raw(),
            "upload bitmap causes",
        )
        .unwrap();
        for y in 0..height {
            for x in 0..width {
                for h in 1..=height - y {
                    for w in [1, width - x] {
                        let initial = vec![0xa5u8; count.div_ceil(8)];
                        crate::cuda::cuda_copy_async(
                            device_bits.pointer,
                            initial.as_ptr().cast(),
                            initial.len(),
                            1,
                            stream.raw(),
                            "initialize bitmap guards",
                        )
                        .unwrap();
                        crate::cuda::check(
                            unsafe {
                                cugeo_raster_cuda_pack_status_impl(
                                    device_status.pointer.cast(),
                                    device_bits.pointer.cast(),
                                    x,
                                    y,
                                    w,
                                    h,
                                    width,
                                    stream.raw(),
                                )
                            },
                            "pack partial rectangle",
                        )
                        .unwrap();
                        let mut actual = initial.clone();
                        crate::cuda::cuda_copy_async(
                            actual.as_mut_ptr().cast(),
                            device_bits.pointer,
                            actual.len(),
                            2,
                            stream.raw(),
                            "read partial bitmap",
                        )
                        .unwrap();
                        crate::cuda::check(
                            unsafe { crate::cuda::synchronize(stream.0) },
                            "complete bitmap read",
                        )
                        .unwrap();
                        let mut expected = initial;
                        for i in 0..count {
                            if (x..x + w).contains(&(i % width))
                                && (y..y + h).contains(&(i / width))
                            {
                                if status[i] == 0 {
                                    expected[i / 8] |= 1 << (i % 8);
                                } else {
                                    expected[i / 8] &= !(1 << (i % 8));
                                }
                            }
                        }
                        assert_eq!(
                            actual, expected,
                            "rectangle {x},{y},{w},{h} in {width}x{height}"
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 0);
    println!("independent partial validity rectangles compared: {compared}");
}

#[derive(Clone)]
enum AfterWave {
    Cancel(crate::io::ReadCancellation),
    Truncate(Arc<std::fs::File>),
    None,
}

struct CancelAfterWave(Geometry, AfterWave);

impl HostGeometry for CancelAfterWave {
    fn sampler(&self) -> &crate::AffinePlan {
        self.0.sampler()
    }
    fn cancelled(&self) -> bool {
        self.0.cancelled()
    }
    fn retained_host_bytes(&self) -> usize {
        self.0.retained_host_bytes()
    }
    fn host_scratch_bytes(&self, tile: PixelWindow) -> Result<usize> {
        self.0.host_scratch_bytes(tile)
    }
    fn host_map<'a>(
        &self,
        tile: PixelWindow,
        scratch: &'a mut [u8],
        pixels: &mut crate::mapped_file::host_storage::AlignedBytes,
        budget: usize,
        memory: &mut WorkingMemory,
    ) -> Result<HostMap<'a>> {
        self.0.host_map(tile, scratch, pixels, budget, memory)
    }
}

impl DeviceGeometry for CancelAfterWave {
    fn prepare_device(
        &self,
        context: usize,
        pixels: usize,
        resource: Option<&MemoryResource>,
        stream: usize,
        budget: usize,
    ) -> Result<Box<dyn PreparedGeometry>> {
        Ok(Box::new(CancelPrepared {
            inner: self
                .0
                .prepare_device(context, pixels, resource, stream, budget)?,
            after: self.1.clone(),
        }))
    }
    fn device_scratch_bytes(&self, tile: PixelWindow, budget: usize) -> Result<usize> {
        self.0.device_scratch_bytes(tile, budget)
    }
    fn retry_device_storage(&self) -> bool {
        self.0.retry_device_storage()
    }
    fn preparation_device_bytes(&self) -> usize {
        self.0.preparation_device_bytes()
    }
    fn preparation_host_bytes(&self, tile: PixelWindow) -> Result<usize> {
        self.0
            .preparation_host_bytes(tile)?
            .checked_add(
                std::mem::size_of::<CancelPrepared>()
                    + std::mem::size_of::<CancelMap>()
                    + 4 * std::mem::size_of::<usize>(),
            )
            .ok_or_else(|| crate::Error::ResourceLimit("qualification controls overflow".into()))
    }
    fn coordinate_storage(&self) -> (usize, usize) {
        self.0.coordinate_storage()
    }
}

struct CancelPrepared {
    inner: Box<dyn PreparedGeometry>,
    after: AfterWave,
}
impl PreparedGeometry for CancelPrepared {
    fn preparation_counters(&self) -> Result<(usize, usize)> {
        self.inner.preparation_counters()
    }
    unsafe fn enqueue(
        &self,
        io: crate::mapped_file::DeviceGeometryIo,
        work: &mut crate::mapped_file::GeometryWork,
    ) -> Result<Box<dyn crate::mapped_file::DeviceMap>> {
        Ok(Box::new(CancelMap {
            inner: self.inner.enqueue(io, work)?,
            after: self.after.clone(),
            submitted: Cell::new(false),
        }))
    }
}
struct CancelMap {
    inner: Box<dyn crate::mapped_file::DeviceMap>,
    after: AfterWave,
    submitted: Cell<bool>,
}
impl crate::mapped_file::DeviceMap for CancelMap {
    fn retained_host_bytes(&self) -> Result<usize> {
        self.inner.retained_host_bytes()
    }
    fn source_pixel_map(&self) -> Result<crate::cuda::SourcePixelMap> {
        self.inner.source_pixel_map()
    }
    fn composed_peak_bytes(&self) -> usize {
        self.inner.composed_peak_bytes()
    }
    fn geometry_result(&mut self, work: &mut crate::mapped_file::GeometryWork) -> Result<()> {
        self.inner.geometry_result(work)
    }
    fn storage(&self) -> Option<crate::mapped_file::GeometryStorage> {
        self.inner.storage()
    }
    fn source_window(&self) -> Result<Option<Option<PixelWindow>>> {
        self.inner.source_window()
    }
    unsafe fn sample(
        &self,
        io: crate::decode_sampling::DecodeSamplingIo,
        origin: Option<(usize, usize)>,
        stream: usize,
    ) -> Result<Option<Box<dyn crate::mapped_file::FileSample>>> {
        let result = self.inner.sample(io, origin, stream)?;
        self.submitted.set(true);
        Ok(result)
    }
    fn close(&mut self) -> Result<usize> {
        let waits = self.inner.close()?;
        if self.submitted.get() {
            match &self.after {
                AfterWave::Cancel(token) => token.cancel(),
                AfterWave::Truncate(file) => file
                    .set_len(0)
                    .map_err(|error| crate::Error::Io(error.to_string()))?,
                AfterWave::None => (),
            }
        }
        Ok(waits)
    }
}

#[test]
#[ignore = "requires admitted CUDA hardware; registered file cancellation"]
fn cancellation_between_completed_registered_waves() {
    registered_file_after_wave(false);
}

#[test]
#[ignore = "requires admitted CUDA hardware; real file failure after submission"]
fn io_failure_after_completed_registered_wave() {
    registered_file_after_wave(true);
}

fn registered_file_after_wave(truncate: bool) {
    // geolocation.md: cancellation stops subsequent atomic waves, drains and
    // preserves unsubmitted pixels/status/bits. Map close follows sampler drain.
    let identity = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "registered-cancel-{}-{identity}.tif",
        std::process::id()
    ));
    let values: Vec<u16> = (0..6)
        .flat_map(|r| (0..8).map(move |c| 1 + 7 * r + 3 * c))
        .collect();
    let input = unsafe {
        NativeRaster::from_raw(
            values.as_ptr().cast(),
            values.len() * 2,
            8,
            6,
            1,
            16,
            2,
            2,
            NativeSampleType::U16,
        )
    }
    .unwrap();
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        8,
        6,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap();
    let profile = if truncate {
        profile.with_block_layout(crate::TiffWriteBlockLayout::Strips { rows_per_strip: 1 })
    } else {
        profile
    };
    RasterWritePlan::new(profile, &input)
        .unwrap()
        .write(&path, &input, values.len() * 2)
        .unwrap();
    let original_file = truncate.then(|| std::fs::read(&path).unwrap());
    let truncated_file =
        truncate.then(|| Arc::new(std::fs::OpenOptions::new().write(true).open(&path).unwrap()));
    let source = Arc::new(crate::io::Dataset::open(&path).unwrap());
    let crs = crate::Crs::from_epsg(32631).unwrap();
    let x = [6., 2., 6., 2.];
    let y = [
        1.5 * (1. + 6. / 1024.),
        1.5 * (1. + 2. / 1024.),
        4.5 * (1. + 6. / 1024.),
        4.5 * (1. + 2. / 1024.),
    ];
    let grid = crate::geolocation::GeolocationGrid::new(
        crate::geolocation::Coordinates::Dense {
            x: crate::geolocation::CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
            y: crate::geolocation::CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
        },
        8,
        6,
        &crs,
        crate::geolocation::Registration::new(
            [8., 0.],
            [-4., 3.],
            crate::geolocation::RegistrationConvention::PixelCenter,
        )
        .unwrap(),
        None,
    )
    .unwrap();
    let plan = CudaPlan::new(
        grid,
        crate::GeoGrid::new(4, 2, [0., 2., 0., 0., 0., 2.]).unwrap(),
        "EPSG:32631",
        1,
        crate::DataType::U16,
        crate::WarpOptions {
            interpolation: crate::Interpolation::Nearest,
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            source_nodata: None,
            output_fill: 233.,
        },
        None,
    )
    .unwrap();
    let file = FileWarp::new(
        plan.clone(),
        crate::FileWarpSource::Tiff(source),
        0,
        None,
        crate::FileWarpOptions {
            memory_budget_bytes: 1 << 24,
            preferred_tile: crate::TileShape {
                width: 2,
                height: 1,
            },
            minimum_tile: crate::TileShape {
                width: 1,
                height: 1,
            },
            trace: true,
            retained_auxiliary_bytes: 0,
            retained_creation_bytes: 0,
        },
    )
    .unwrap();
    let cancellation = crate::io::ReadCancellation::new();
    // Every borrowed field and CRS outlives the erased plan and all executions.
    let plan = unsafe { std::mem::transmute::<Rc<CudaPlan<'_>>, Rc<CudaPlan<'static>>>(plan) };
    let stream = TestStream::non_blocking();
    let output = DeviceAllocation::new(28);
    let device_status = DeviceAllocation::new(8);
    let device_bits = DeviceAllocation::new(1);
    for phase in 0..if truncate { 2 } else { 3 } {
        if truncate && phase == 1 {
            std::fs::write(&path, original_file.as_ref().unwrap()).unwrap();
        }
        let after = if truncate && phase == 0 {
            AfterWave::Truncate(truncated_file.as_ref().unwrap().clone())
        } else if truncate {
            AfterWave::None
        } else {
            AfterWave::Cancel(cancellation.clone())
        };
        let geometry = CancelAfterWave(
            Geometry {
                plan: plan.clone(),
                upload_bytes: 64,
                coordinate_spans: 64,
                worker_limit: Cell::new(usize::MAX),
                last_workers: Cell::new(0),
                cancellation: Some(cancellation.clone()),
            },
            after,
        );
        let initial = [197u16; 14];
        crate::cuda::cuda_copy_async(
            output.pointer,
            initial.as_ptr().cast(),
            28,
            1,
            stream.raw(),
            "initialize cancellation guards",
        )
        .unwrap();
        let mut status = [109u8; 8];
        let mut bits = [0xa5u8];
        crate::cuda::cuda_copy_async(
            device_status.pointer,
            status.as_ptr().cast(),
            8,
            1,
            stream.raw(),
            "initialize cancellation status",
        )
        .unwrap();
        crate::cuda::cuda_copy_async(
            device_bits.pointer,
            bits.as_ptr().cast(),
            1,
            1,
            stream.raw(),
            "initialize cancellation validity",
        )
        .unwrap();
        if phase == 2 {
            cancellation.reset();
        }
        let view = unsafe {
            crate::memory::RasterViewMut::from_raw(
                output.pointer.cast::<u8>().add(2),
                26,
                4,
                2,
                1,
                12,
                2,
                2,
                crate::DataType::U16,
                crate::memory::Residency::CudaDevice,
            )
        }
        .unwrap();
        let execution = unsafe {
            file.controller.enqueue_cuda(
                &geometry,
                view,
                device_status.pointer.cast(),
                8,
                device_bits.pointer.cast(),
                1,
                Some(28 + 8 + 1),
                stream.raw(),
            )
        };
        let facts = if truncate && phase == 0 {
            let failure = match execution {
                Err(failure) => failure,
                Ok(mut execution) => {
                    execution.close().unwrap();
                    panic!("truncated source completed without its required I/O error");
                }
            };
            assert!(matches!(failure.error, crate::Error::Io(_)));
            assert_eq!(failure.receipt.resource_retry_count, 0);
            *failure.receipt
        } else {
            let mut execution = execution.unwrap();
            execution.wait().unwrap();
            let facts = execution.receipt().clone();
            execution.close().unwrap();
            drop(execution);
            facts
        };
        crate::cuda::cuda_copy_async(
            status.as_mut_ptr().cast(),
            device_status.pointer,
            8,
            2,
            stream.raw(),
            "read cancellation statuses",
        )
        .unwrap();
        crate::cuda::cuda_copy_async(
            bits.as_mut_ptr().cast(),
            device_bits.pointer,
            1,
            2,
            stream.raw(),
            "read cancellation validity",
        )
        .unwrap();
        let mut actual = initial;
        crate::cuda::cuda_copy_async(
            actual.as_mut_ptr().cast(),
            output.pointer,
            28,
            2,
            stream.raw(),
            "read cancellation guards",
        )
        .unwrap();
        crate::cuda::check(
            unsafe { crate::cuda::synchronize(stream.0) },
            "finish cancellation read",
        )
        .unwrap();
        let mut expected = initial;
        let mut flags = [109u8; 8];
        let mut expected_bits = 0xa5u8;
        for wave in facts.waves.as_ref().unwrap() {
            let w = wave.destination;
            for row in w.y..w.y + w.height {
                for column in w.x..w.x + w.width {
                    let sx = 2 * column + 1;
                    let sy = ((2 * row + 1) * 1024) / (1024 + sx);
                    expected[1 + row * 6 + column] = (1 + 7 * sy + 3 * sx) as u16;
                    flags[row * 4 + column] = 0;
                    expected_bits |= 1 << (row * 4 + column);
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(status, flags);
        assert_eq!(bits, [expected_bits]);
        assert_eq!(facts.requested_pixels, 8);
        assert_eq!(facts.submitted_pixels, facts.completed_pixels);
        if truncate {
            assert!(!facts.cancelled);
            if phase == 0 {
                assert!(!facts.complete);
                assert!(facts.completed_pixels > 0 && facts.completed_pixels < 8);
            } else {
                assert!(facts.complete);
                assert_eq!(facts.completed_pixels, 8);
            }
        } else if phase == 1 {
            assert!(facts.complete && facts.cancelled);
            assert_eq!(facts.completed_pixels, 0);
            assert_eq!(facts.wave_count, 0);
        } else {
            assert!(facts.complete && facts.cancelled);
            assert!(facts.completed_pixels > 0 && facts.completed_pixels < 8);
            assert_eq!(facts.wave_count, 1);
        }
    }
    std::fs::remove_file(path).unwrap();
}
