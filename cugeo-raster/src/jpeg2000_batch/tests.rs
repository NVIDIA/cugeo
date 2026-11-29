// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn explicit_pool(context: usize, lanes: usize) -> Pool {
    let resource = |residency, bytes| {
        MemoryResource::cuda_async_pool(unsafe {
            crate::MemoryResourceOptions::new(
                crate::MemoryResourceKind::CudaAsyncPool,
                residency,
                context,
                0,
                256,
                bytes,
                128,
            )
            .unwrap()
        })
        .unwrap()
    };
    let config = PoolConfig::new(
        context,
        &(
            resource(crate::memory::Residency::CudaDevice, 64 << 20),
            resource(crate::memory::Residency::PinnedHost, 8 << 20),
        ),
        lanes,
        0,
        None,
    )
    .unwrap();
    match Pool::create(&config).unwrap() {
        PoolAcquisition::Acquired(pool) => pool,
        PoolAcquisition::WouldBlock => panic!("unassociated native pool admission blocked"),
    }
}

use super::*;

#[test]
#[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
fn transaction_busy_query_and_reuse_preserve_banks_and_pixels() {
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        let mut stream = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let windows = [
            Window::new(0, 0, 4, 4).unwrap(),
            Window::new(64, 48, 4, 4).unwrap(),
        ];
        let pool_owner = explicit_pool(context as usize, 2);
        let shared = pool_owner.shared().unwrap();
        let options = Jpeg2000BatchOptions {
            context: context as usize,
            stream: stream as usize,
            max_compressed_bytes: 1024 * 1024,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 2,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        let account = Account::new(0);
        let outputs: Vec<_> = (0..3)
            .map(|_| {
                DeviceAllocation::new(128, context as usize, stream as usize, None, Some(&account))
                    .unwrap()
            })
            .collect();
        let output = |index: usize| {
            Jpeg2000BatchOutputSpec::new(
                outputs[index].pointer as *mut u8,
                2,
                4,
                4,
                4,
                crate::tiff::NativeSampleType::U8,
                64,
                16,
                4,
                1,
                128,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap()
        };
        for fail_before_decode in [true, false] {
            let retry_pool = explicit_pool(context as usize, 2);
            let retry_source = Arc::new(Jpeg2000Source::open(source.path()).unwrap());
            let retained = if fail_before_decode {
                let shared = retry_pool.shared().unwrap();
                let device = shared.lock().unwrap().resources.as_ref().unwrap().0.clone();
                Some(
                    DeviceAllocation::new(
                        (64 << 20) - (16 << 10),
                        context as usize,
                        stream as usize,
                        Some(&device),
                        None,
                    )
                    .unwrap(),
                )
            } else {
                retry_pool
                    .submit(&retry_source, &windows, output(0), options, None)
                    .unwrap()
                    .pending()
                    .unwrap()
                    .complete()
                    .unwrap();
                fail_gather_after(0, true);
                None
            };
            let holders = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let competing_pool = retry_pool.clone();
            let competing_source = Arc::clone(&retry_source);
            let competing_outputs = [output(1), output(2)];
            let competing_holders = holders.clone();
            AFTER_CAPACITY_REFUSAL.replace(Some(Box::new(move || {
                drop(retained);
                for output in competing_outputs {
                    competing_holders.borrow_mut().push(
                        competing_pool
                            .submit(&competing_source, &windows, output, options, None)
                            .unwrap()
                            .pending()
                            .unwrap(),
                    );
                }
            })));
            let refused = retry_pool.submit(&retry_source, &windows, output(0), options, None);
            assert_eq!(holders.borrow().len(), 2);
            assert!(matches!(refused, Err(Error::ResourceLimit(_))));
            for mut holder in holders.borrow_mut().drain(..).rev() {
                holder.complete().unwrap();
            }
            retry_pool
                .submit(&retry_source, &windows, output(0), options, None)
                .unwrap()
                .pending()
                .unwrap()
                .complete()
                .unwrap();
        }
        pool_owner
            .submit(&source, &windows, output(0), options, None)
            .unwrap()
            .pending()
            .unwrap()
            .complete()
            .unwrap();
        let holders = {
            let mut state = shared.lock().unwrap();
            (0..3)
                .map(|_| Arc::new(state.decoder.as_mut().unwrap().lane().unwrap()))
                .collect::<Vec<_>>()
        };
        assert!(BatchLane::try_acquire(&holders).unwrap());
        let available = match pool_owner
            .submit(&source, &windows, output(0), options, None)
            .unwrap()
        {
            BatchSubmission::Busy(available) => available,
            BatchSubmission::Submitted(_) => {
                panic!("three of four states must block a two-state claim")
            }
        };
        assert_eq!(
            pool_owner.info().unwrap().leased_states,
            3,
            "provisional group claim leaked"
        );
        for holder in &holders {
            holder.release().unwrap();
        }
        available.wait().unwrap();
        drop(holders);
        let mut first = pool_owner
            .submit(&source, &windows, output(0), options, None)
            .unwrap()
            .pending()
            .unwrap();
        assert_eq!(
            cugeo_raster_jpeg2000_batch_gather_execution_wait_impl(first.gather.handle),
            0
        );
        assert!(
            first.query().unwrap(),
            "completed existing gather event must query ready"
        );
        let (bank_retained, acquired, cleanup) = {
            let pool = shared.lock().unwrap();
            let bank = &pool.banks[first.bank];
            let acquired = BatchLane::try_acquire(&bank.lanes[..2]);
            let cleanup: Vec<_> = if matches!(acquired, Ok(true)) {
                bank.lanes[..2]
                    .iter()
                    .map(|lane| lane.wait().and_then(|_| lane.release()))
                    .collect()
            } else {
                Vec::new()
            };
            (bank.leased, acquired, cleanup)
        };
        for result in cleanup {
            result.unwrap();
        }
        assert!(bank_retained, "query released a bank");
        assert!(!acquired.unwrap(), "ready query released selected states");
        let mut second = pool_owner
            .submit(&source, &windows, output(1), options, None)
            .unwrap()
            .pending()
            .unwrap();
        let before = shared.lock().unwrap().snapshot().unwrap();
        assert!(
            pool_owner
                .submit(&source, &windows, output(2), options, None)
                .unwrap()
                .pending()
                .is_none(),
            "busy selected banks must be successful WOULD_BLOCK/null"
        );
        let after = shared.lock().unwrap().snapshot().unwrap();
        assert_eq!(after, before, "busy bank changed allocation accounting");
        assert!(matches!(
            pool_owner
                .submit(&source, &windows, output(2), options, None)
                .unwrap(),
            BatchSubmission::Busy(_)
        ));
        drop(source);
        second.complete().unwrap();
        first.complete().unwrap();
        let busy = shared.lock().unwrap().busy();
        assert!(!busy, "completed batches retained their bank claims");
        drop(shared);
        pool_owner.trim().unwrap();
        drop(pool_owner);
        let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
        let expected: Vec<_> = windows
            .iter()
            .flat_map(|window| {
                (window.y()..window.y() + 4).flat_map(|y| {
                    oracle[(y * 130 + window.x()) * 4..(y * 130 + window.x() + 4) * 4]
                        .iter()
                        .copied()
                })
            })
            .collect();
        for index in [0, 1] {
            let mut actual = vec![0; 128];
            assert_eq!(
                cudaMemcpy(
                    actual.as_mut_ptr().cast(),
                    outputs[index].pointer as *const c_void,
                    128,
                    2
                ),
                0
            );
            assert_eq!(
                actual, expected,
                "retained reverse-completed group pixels differ from GDAL"
            );
        }
        drop(outputs);
        resources::exercise(context as usize, stream as usize);
        assert_eq!(cudaStreamDestroy(stream), 0);
    }
}

#[test]
#[ignore = "on-demand: requires CUDA and nvJPEG2000; tools/test-jpeg2000-direct.sh"]
fn trim_retires_warmed_cache_before_return_and_preserves_leases() {
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
        fn cudaMalloc(output: *mut *mut c_void, bytes: usize) -> c_int;
        fn cudaFree(output: *mut c_void) -> c_int;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        let mut stream = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
        let source = Jpeg2000Source::open("tests/data/jpeg2000/geojp2_u16_c3.jp2").unwrap();
        let mut pool = explicit_pool(context as usize, 1);
        let mut observer = pool.clone();
        let weak = Arc::downgrade(&pool.shared().unwrap());
        let windows = [Window::new(0, 0, 4, 3).unwrap()];
        let options = Jpeg2000BatchOptions {
            context: context as usize,
            stream: stream as usize,
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        let mut outputs = [ptr::null_mut(); 2];
        let mut pending = Vec::new();
        for output in &mut outputs {
            assert_eq!(cudaMalloc(output, 72), 0);
            let spec = Jpeg2000BatchOutputSpec::new(
                (*output).cast(),
                1,
                4,
                3,
                3,
                crate::tiff::NativeSampleType::U16,
                72,
                24,
                6,
                2,
                72,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap();
            pending.push(
                pool.submit(&source, &windows, spec, options, None)
                    .unwrap()
                    .pending()
                    .unwrap(),
            );
        }
        let capacity = pool.info().unwrap().device.hard_capacity_bytes;
        assert!(matches!(pool.trim(), Err(Error::InvalidArgument(_))));
        assert_eq!(pool.info().unwrap().device.hard_capacity_bytes, capacity);
        assert_eq!(pool.info().unwrap().leased_states, 2);
        pool.close().unwrap();
        drop(source);
        for operation in &mut pending {
            operation.complete().unwrap();
        }
        drop(pending);
        observer.trim().unwrap();
        let info = observer.info().unwrap();
        assert_eq!(info.device.hard_capacity_bytes, capacity);
        assert_eq!(
            (info.warmed_states, info.leased_states, info.pending_banks),
            (0, 0, 0)
        );
        assert_eq!(cuCtxSetCurrent(ptr::null_mut()), 0);
        assert!(matches!(observer.trim(), Err(Error::InvalidArgument(_))));
        assert!(matches!(observer.close(), Err(Error::InvalidArgument(_))));
        assert!(
            weak.upgrade().is_some(),
            "failed explicit close consumed its owner"
        );
        drop(observer);
        assert!(weak.upgrade().is_none());
        let mut restored = context;
        assert_eq!(cuCtxGetCurrent(&mut restored), 0);
        assert!(
            restored.is_null(),
            "final cleanup did not restore the caller context"
        );
        assert_eq!(cuCtxSetCurrent(context), 0);
        let oracle = std::fs::read("tests/data/jpeg2000/geojp2_u16_c3.oracle.bip").unwrap();
        let expected: Vec<_> = (0..3)
            .flat_map(|y| oracle[y * 40 * 6..y * 40 * 6 + 24].iter().copied())
            .collect();
        for output in outputs {
            let mut actual = vec![0u8; 72];
            assert_eq!(cudaMemcpy(actual.as_mut_ptr().cast(), output, 72, 2), 0);
            assert_eq!(
                actual, expected,
                "caller output after source/pool/operation close"
            );
            assert_eq!(cudaFree(output), 0);
        }
        assert_eq!(cudaStreamDestroy(stream), 0);
    }
}

#[test]
fn stacked_bsq_output_validates_before_pointer_use() {
    let spec = Jpeg2000BatchOutputSpec::new(
        2usize as *mut u8,
        4,
        256,
        256,
        2,
        crate::tiff::NativeSampleType::U16,
        2 * 256 * 256 * 2,
        256 * 2,
        2,
        256 * 256 * 2,
        4 * 2 * 256 * 256 * 2,
        Jpeg2000BatchLayout::Bsq,
    )
    .unwrap();
    assert_eq!(spec.logical_bytes().unwrap(), spec.extent);
    assert!(matches!(
        Jpeg2000BatchOutputSpec::new(
            2usize as *mut u8,
            4,
            256,
            256,
            2,
            crate::tiff::NativeSampleType::U16,
            2 * 256 * 256 * 2,
            256 * 2,
            2,
            256 * 256 * 2,
            spec.extent - 1,
            Jpeg2000BatchLayout::Bsq,
        ),
        Err(Error::Buffer(_))
    ));
}

#[test]
fn output_rejects_unaligned_samples_and_request_offsets() {
    for (pointer, batch_stride) in [(1usize, 24usize), (2, 25)] {
        let error = Jpeg2000BatchOutputSpec::new(
            pointer as *mut u8,
            2,
            3,
            4,
            1,
            crate::tiff::NativeSampleType::U16,
            batch_stride,
            6,
            2,
            24,
            64,
            Jpeg2000BatchLayout::Bsq,
        )
        .unwrap_err();
        assert!(error.to_string().contains("aligned to the sample type"));
    }
}

#[test]
fn singleton_channel_preserves_positive_unused_stride_and_extent_checks() {
    for layout in [Jpeg2000BatchLayout::Bip, Jpeg2000BatchLayout::Bsq] {
        let check = |band_stride, extent| {
            Jpeg2000BatchOutputSpec::new(
                2usize as *mut u8,
                2,
                3,
                4,
                1,
                crate::tiff::NativeSampleType::U16,
                24,
                6,
                2,
                band_stride,
                extent,
                layout,
            )
        };
        assert!(check(50, 48).is_ok());
        assert!(matches!(check(50, 47), Err(Error::Buffer(_))));
        assert!(matches!(check(0, 48), Err(Error::Buffer(_))));
    }
}

#[test]
fn singleton_output_requires_full_packed_batch_stride_in_both_layouts() {
    for (layout, row, pixel, band) in [
        (Jpeg2000BatchLayout::Bip, 24, 6, 2),
        (Jpeg2000BatchLayout::Bsq, 8, 2, 24),
    ] {
        let check = |stride| {
            Jpeg2000BatchOutputSpec::new(
                0x1000usize as *mut u8,
                1,
                4,
                3,
                3,
                crate::tiff::NativeSampleType::U16,
                stride,
                row,
                pixel,
                band,
                72,
                layout,
            )
        };
        assert!(matches!(check(0), Err(Error::Buffer(_))));
        assert!(matches!(check(70), Err(Error::Unsupported(_))));
        assert!(check(72).is_ok());
        assert!(check(74).is_ok());
    }
}

#[test]
fn selected_batch_checks_pitched_extent_before_submission() {
    let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    let windows = [Window::new(3, 2, 4, 3).unwrap(); 2];
    for (layout, row, pixel, band, span) in [
        (Jpeg2000BatchLayout::Bip, 24, 5, 1, 68),
        (Jpeg2000BatchLayout::Bsq, 8, 1, 24, 116),
    ] {
        let output = |extent| {
            Jpeg2000BatchOutputSpec::new(
                0x1000usize as *mut u8,
                2,
                4,
                3,
                5,
                crate::tiff::NativeSampleType::U8,
                128,
                row,
                pixel,
                band,
                extent,
                layout,
            )
        };
        assert!(matches!(output(128 + span - 1), Err(Error::Buffer(_))));
        let output = output(128 + span).unwrap();
        let bind = |select| {
            BoundBatch::build(
                &[&source],
                BatchSelection::Source(Some(select)),
                &windows,
                output,
            )
        };
        let batch = bind(&[4, 1, 4, 2, 1]).unwrap();
        assert_eq!(output.logical_bytes().unwrap(), 120);
        assert_eq!(batch.pixel_stride, 4);
        assert!(matches!(
            bind(&[5, 1, 4, 2, 1]),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(bind(&[4, 1]), Err(Error::InvalidArgument(_))));
    }
}

#[test]
fn composite_planes_respect_request_padding() {
    let spec = |address, extent| {
        Jpeg2000BatchOutputSpec::new(
            address as *mut u8,
            2,
            4,
            3,
            6,
            crate::tiff::NativeSampleType::U16,
            160,
            8,
            2,
            24,
            extent,
            Jpeg2000BatchLayout::Bsq,
        )
    };
    assert!(matches!(spec(0x1000, 303), Err(Error::Buffer(_))));
    let output = spec(0x1000, 512).unwrap();
    for channel in 0..6 {
        let plane = output.channel(channel).unwrap();
        assert_eq!(plane.pointer as usize, 0x1000 + channel * 24);
        assert_eq!(plane.bands, 1);
        assert_eq!(plane.batch_stride, 160);
        assert_eq!(plane.extent, 512 - channel * 24);
    }
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000"]
fn safe_composite_widens_byte_sources_in_the_native_gather() {
    use crate::{Sentinel2AssetKind, Sentinel2Product};

    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
    }

    let fixture = "tests/data/sentinel2_safe/SUBDATASETS";
    let product = Sentinel2Product::open(format!("{fixture}/L2A.SAFE")).unwrap();
    let scl = product
        .open_asset(Sentinel2AssetKind::Scl, Some(20))
        .unwrap();
    let aot = product
        .open_asset(Sentinel2AssetKind::Aot, Some(20))
        .unwrap();
    drop(product);
    let (width, height) = (scl.grid().width, scl.grid().height);
    let reference = std::fs::read(format!("{fixture}/PIXELS/L2A/20m/full.raw")).unwrap();
    assert_eq!(reference.len(), 11 * width * height * 2);
    let window = Window::new(7, 4, 5, 3).unwrap();
    let mut expected = Vec::new();
    for index in [8, 6, 8] {
        for row in window.y()..window.y() + window.height() {
            let begin = ((index * height + row) * width + window.x()) * 2;
            expected.extend_from_slice(&reference[begin..begin + 2 * window.width()]);
        }
    }
    let channel_bytes = 2 * window.width() * window.height();
    assert_ne!(
        expected[..channel_bytes],
        expected[channel_bytes..2 * channel_bytes]
    );
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let (mut context, mut stream) = (ptr::null_mut(), ptr::null_mut());
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
        let options = Jpeg2000BatchOptions {
            context: context as usize,
            stream: stream as usize,
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 2,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        let account = Account::new(0);
        let allocation = DeviceAllocation::new(
            expected.len(),
            options.context,
            options.stream,
            None,
            Some(&account),
        )
        .unwrap();
        let output = Jpeg2000BatchOutputSpec::new(
            allocation.pointer as *mut u8,
            1,
            window.width(),
            window.height(),
            3,
            crate::NativeSampleType::U16,
            expected.len(),
            2 * window.width(),
            2,
            channel_bytes,
            expected.len(),
            Jpeg2000BatchLayout::Bsq,
        )
        .unwrap();
        let pool = explicit_pool(options.context, 2);
        let receipt = pool
            .submit_bindings(
                &[scl.source(), aot.source()],
                BatchSelection::Composite(&[0, 1, 0]),
                &[window],
                output,
                options,
            )
            .unwrap()
            .pending()
            .unwrap()
            .complete()
            .unwrap();
        let mut actual = vec![0u8; expected.len()];
        assert_eq!(
            cudaMemcpy(
                actual.as_mut_ptr().cast(),
                allocation.pointer as *const c_void,
                actual.len(),
                2
            ),
            0
        );
        assert_eq!(actual, expected);
        assert_eq!(receipt.requested_bytes, expected.len());
        assert_eq!(receipt.conversion_bytes, 2 * channel_bytes);
        drop(pool);
        drop(allocation);
        assert_eq!(cudaStreamDestroy(stream), 0);
    }
}

mod resources {
    include!("resource_tests.rs");
    include!("completion_tests.rs");
}
