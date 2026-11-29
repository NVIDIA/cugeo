// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand GPU coverage; pixels come from the pinned GDAL 3.8.4 fixtures.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn query_completed_consumers_retire_on_allocation_streams() {
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        let context = context as usize;
        let mut streams = [ptr::null_mut(); 2];
        for stream in &mut streams {
            assert_eq!(cudaStreamCreateWithFlags(stream, 1), 0);
        }
        let (resources, observed) = pair(context, 64 << 20, 8 << 20);
        let admission = crate::memory_resource::MemoryAdmission::try_new(64 << 20, 1).unwrap();
        let config = PoolConfig::new(context, &resources, 2, 0, Some(&admission)).unwrap();
        let pool = match Pool::create(&config).unwrap() {
            PoolAcquisition::Acquired(pool) => pool,
            PoolAcquisition::WouldBlock => panic!("initial admission blocked"),
        };
        let sources = [
            Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap(),
            Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap(),
        ];
        let window = Window::new(1, 2, 4, 4).unwrap();
        let mut outputs = [ptr::null_mut(); 3];
        for output in &mut outputs {
            assert_eq!(cudaMalloc(output, 64), 0);
        }
        for (index, source) in [0, 1, 0].into_iter().enumerate() {
            let bands = sources[source].info().components;
            let output = Jpeg2000BatchOutputSpec::new(
                outputs[index].cast(),
                1,
                4,
                4,
                bands,
                crate::tiff::NativeSampleType::U8,
                16 * bands,
                4 * bands,
                bands,
                1,
                16 * bands,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap();
            let options = Jpeg2000BatchOptions {
                context,
                stream: streams[index.min(1)] as usize,
                max_compressed_bytes: 1 << 20,
                device_scratch: Jpeg2000ScratchLimit::Unknown,
                pinned_scratch: Jpeg2000ScratchLimit::Unknown,
                decoder_lanes: 0,
                arena_capacity_bytes: 0,
                native_capacity_bytes: 0,
            };
            let mut pending = pool
                .submit(&sources[source], &[window], output, options, None)
                .unwrap()
                .pending()
                .unwrap();
            while !pending.query().unwrap() {
                std::thread::yield_now();
            }
            let receipt = pending.complete().unwrap();
            assert_eq!(receipt.output_bytes, 16 * bands);
            let info = pool.info().unwrap();
            // docs/memory-resources.md: accounting is exact requested bytes.
            assert_eq!(info.device.current_bytes, observed_bytes(&observed[0]));
            assert_eq!(info.pinned.current_bytes, observed_bytes(&observed[1]));
            assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
        }
        pool.trim().unwrap();
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(resources.1.info().unwrap().current_bytes, 0);
        drop(pool);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        for (index, source, stem) in [
            (0, 0, "raw_u8_c4_tiled"),
            (1, 1, "raw_u8_c1"),
            (2, 0, "raw_u8_c4_tiled"),
        ] {
            let info = sources[source].info();
            let oracle = std::fs::read(format!("tests/data/jpeg2000/{stem}.oracle.bip")).unwrap();
            let expected: Vec<_> = (2..6)
                .flat_map(|y| {
                    oracle[(y * info.width + 1) * info.components
                        ..(y * info.width + 5) * info.components]
                        .iter()
                        .copied()
                })
                .collect();
            let mut actual = vec![0u8; expected.len()];
            assert_eq!(
                cudaMemcpy(actual.as_mut_ptr().cast(), outputs[index], actual.len(), 2),
                0
            );
            assert_eq!(actual, expected, "query-completed {stem} differs from GDAL");
        }
        for output in outputs {
            assert_eq!(cudaFree(output), 0);
        }
        for stream in streams {
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }
}

// On-demand GPU lifecycle coverage with independent GDAL 3.8.4 pixels.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn consumer_edges_survive_partial_failure_waves_and_bank_reuse() {
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        fn cugeo_raster_layout_cuda_test_fail_order_after(accepted: c_int);
        fn cugeo_raster_layout_cuda_test_inject_failures(start: u32, end: u32, free: u32);
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        let context = context as usize;
        let mut streams = [ptr::null_mut(); 2];
        for stream in &mut streams {
            assert_eq!(cudaStreamCreateWithFlags(stream, 1), 0);
        }
        let (resources, observed) = pair(context, 64 << 20, 8 << 20);
        let admission = crate::memory_resource::MemoryAdmission::try_new(64 << 20, 1).unwrap();
        let config = PoolConfig::new(context, &resources, 2, 0, Some(&admission)).unwrap();
        let mut pool = match Pool::create(&config).unwrap() {
            PoolAcquisition::Acquired(pool) => pool,
            PoolAcquisition::WouldBlock => panic!("initial admission blocked"),
        };
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let windows = [
            Window::new(0, 0, 4, 4).unwrap(),
            Window::new(64, 0, 4, 4).unwrap(),
            Window::new(0, 48, 4, 4).unwrap(),
            Window::new(64, 48, 4, 4).unwrap(),
            Window::new(2, 3, 4, 4).unwrap(),
        ];
        let mut outputs = [ptr::null_mut(); 3];
        for output in &mut outputs {
            assert_eq!(cudaMalloc(output, windows.len() * 64), 0);
        }
        let output = |index: usize, count| {
            Jpeg2000BatchOutputSpec::new(
                outputs[index].cast(),
                count,
                4,
                4,
                4,
                crate::tiff::NativeSampleType::U8,
                64,
                16,
                4,
                1,
                windows.len() * 64,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap()
        };
        let options = |index: usize| Jpeg2000BatchOptions {
            context,
            stream: streams[index % 2] as usize,
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        for index in 0..2 {
            pool.read_many(&source, &windows[..2], output(0, 2), options(index), None)
                .unwrap();
        }
        let gate = Arc::new(Gate {
            entered: AtomicBool::new(false),
            released: AtomicBool::new(false),
        });
        let (release, await_release) = std::sync::mpsc::channel();
        let opener = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let _ = await_release.recv_timeout(std::time::Duration::from_secs(30));
                gate.released.store(true, Ordering::Release);
            })
        };
        assert_eq!(
            cudaLaunchHostFunc(streams[0], self::gate, Arc::as_ptr(&gate) as *mut c_void),
            0
        );
        let mut first = pool
            .submit(&source, &windows[..2], output(0, 2), options(0), None)
            .unwrap()
            .pending()
            .unwrap();
        let ready = first.query();
        let trim = pool.trim();
        release.send(()).unwrap();
        opener.join().unwrap();
        assert!(!ready.unwrap(), "blocked gather reported complete");
        assert!(matches!(trim, Err(Error::InvalidArgument(_))));
        while !first.query().unwrap() {
            std::thread::yield_now();
        }
        let handle = first.gather.handle;
        let retained = pool.info().unwrap().device.current_bytes;
        cugeo_raster_layout_cuda_test_fail_order_after(1);
        assert!(matches!(first.complete(), Err(Error::Cuda(_))));
        assert_eq!(
            first.gather.handle, handle,
            "failed edge consumed its event owner"
        );
        assert_eq!(pool.info().unwrap().pending_banks, 1);
        assert_eq!(pool.info().unwrap().device.current_bytes, retained);
        cugeo_raster_layout_cuda_test_inject_failures(1, 0, 0);
        assert!(matches!(first.complete(), Err(Error::Cuda(_))));
        assert_eq!(
            first.gather.handle, handle,
            "failed close consumed its event owner"
        );
        assert_eq!(pool.info().unwrap().pending_banks, 1);
        first.complete().unwrap();
        first.complete().unwrap();
        let mut second = pool
            .submit(&source, &windows[..3], output(1, 3), options(1), None)
            .unwrap()
            .pending()
            .unwrap();
        let mut third = pool
            .submit(
                &source,
                &windows,
                output(2, windows.len()),
                options(1),
                None,
            )
            .unwrap()
            .pending()
            .unwrap();
        assert_eq!(pool.info().unwrap().pending_banks, 2);
        while !third.query().unwrap() {
            std::thread::yield_now();
        }
        assert!(third.complete().unwrap().wave_count > 1);
        while !second.query().unwrap() {
            std::thread::yield_now();
        }
        assert!(second.complete().unwrap().wave_count > 1);
        // docs/memory-resources.md: logical charges match provider requested bytes.
        assert_eq!(
            pool.info().unwrap().device.current_bytes,
            observed_bytes(&observed[0])
        );
        assert_eq!(
            pool.info().unwrap().pinned.current_bytes,
            observed_bytes(&observed[1])
        );
        pool.trim().unwrap();
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(resources.1.info().unwrap().current_bytes, 0);
        assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
        let mut last = pool
            .submit(&source, &windows[..2], output(0, 2), options(1), None)
            .unwrap()
            .pending()
            .unwrap();
        pool.shutdown().unwrap();
        pool.close().unwrap();
        drop(source);
        while !last.query().unwrap() {
            std::thread::yield_now();
        }
        last.complete().unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(resources.1.info().unwrap().current_bytes, 0);
        let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
        for (index, count) in [2, 3, windows.len()].into_iter().enumerate() {
            let expected: Vec<_> = windows[..count]
                .iter()
                .flat_map(|w| {
                    (w.y()..w.y() + 4).flat_map(|y| {
                        oracle[(y * 130 + w.x()) * 4..(y * 130 + w.x() + 4) * 4]
                            .iter()
                            .copied()
                    })
                })
                .collect();
            let mut actual = vec![0u8; expected.len()];
            assert_eq!(
                cudaMemcpy(actual.as_mut_ptr().cast(), outputs[index], actual.len(), 2),
                0
            );
            assert_eq!(actual, expected, "retired wave/bank differs from GDAL");
        }
        for output in outputs {
            assert_eq!(cudaFree(output), 0);
        }
        for stream in streams {
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }
}

struct CompletionSend(PendingBatch);
unsafe impl Send for CompletionSend {}

struct CompletionController {
    release: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl CompletionController {
    fn open(&mut self) {
        if let Some(release) = self.release.take() {
            let _ = release.send(());
        }
        if let Some(worker) = self.worker.take() {
            worker.join().unwrap();
        }
    }
}

impl Drop for CompletionController {
    fn drop(&mut self) {
        self.open();
    }
}

// On-demand GPU progress with a retained host observer and independent caller stream.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn completion_observation_allows_other_stream_progress_and_shutdown() {
    gated_completion_progress(CompletionProgress::HostCompletion);
}

// On-demand ordinary CUDA progress with A's caller queue gated through B's completion.
// Instrumented host observation can serialize across gated queues in the context.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn caller_stream_gate_allows_independent_completion() {
    gated_completion_progress(CompletionProgress::CudaCompletion);
}

// On-demand GPU ownership coverage while both host observation phases are active.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn lane_observation_allows_pool_info_shutdown_and_availability() {
    gated_completion_progress(CompletionProgress::SdkObservation);
}

enum CompletionProgress {
    HostCompletion,
    CudaCompletion,
    SdkObservation,
}

fn gated_completion_progress(mode: CompletionProgress) {
    let independent_completion = !matches!(mode, CompletionProgress::SdkObservation);
    let host_observation_gate = matches!(mode, CompletionProgress::HostCompletion);
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        let context = context as usize;
        let mut streams = [ptr::null_mut(); 2];
        for stream in &mut streams {
            assert_eq!(cudaStreamCreateWithFlags(stream, 1), 0);
        }
        let (resources, _observed) = pair(context, 64 << 20, 8 << 20);
        let config = PoolConfig::new(context, &resources, 2, 0, None).unwrap();
        let pool = match Pool::create(&config).unwrap() {
            PoolAcquisition::Acquired(pool) => pool,
            PoolAcquisition::WouldBlock => panic!(),
        };
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let window = Window::new(1, 2, 4, 4).unwrap();
        let mut outputs = [ptr::null_mut(); 3];
        for output in &mut outputs {
            assert_eq!(cudaMalloc(output, 64), 0);
        }
        let addresses = outputs.map(|pointer| pointer as usize);
        let stream_values = [streams[0] as usize, streams[1] as usize];
        let output = move |i: usize| {
            Jpeg2000BatchOutputSpec::new(
                addresses[i] as *mut u8,
                1,
                4,
                4,
                4,
                crate::tiff::NativeSampleType::U8,
                64,
                16,
                4,
                1,
                64,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap()
        };
        let options = move |i: usize| Jpeg2000BatchOptions {
            context,
            stream: stream_values[i],
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        pool.read_many(&source, &[window], output(0), options(0), None)
            .unwrap();
        pool.read_many(&source, &[window], output(1), options(1), None)
            .unwrap();
        for (stream, output) in streams.iter().zip(&outputs[..2]) {
            assert_eq!(cudaMemsetAsync(*output, 0xa5, 64, *stream), 0);
        }
        let gate = Arc::new(Gate {
            entered: AtomicBool::new(false),
            released: AtomicBool::new(false),
        });
        let (resume, observation_resume) = std::sync::mpsc::channel();
        let (release, await_release) = std::sync::mpsc::channel();
        let safety_release = Arc::new(AtomicBool::new(false));
        let controller = {
            let gate = Arc::clone(&gate);
            let safety_release = Arc::clone(&safety_release);
            let worker = std::thread::spawn(move || {
                if await_release
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .is_err()
                {
                    safety_release.store(true, Ordering::Release);
                }
                gate.released.store(true, Ordering::Release);
                if host_observation_gate {
                    let _ = resume.send(());
                }
            });
            CompletionController {
                release: Some(release),
                worker: Some(worker),
            }
        };
        if !host_observation_gate {
            assert_eq!(
                cudaLaunchHostFunc(streams[0], self::gate, Arc::as_ptr(&gate) as *mut c_void),
                0
            );
        }
        let mut first = CompletionSend(
            pool.submit(&source, &[window], output(0), options(0), None)
                .unwrap()
                .pending()
                .unwrap(),
        );
        let (observing, observed) = std::sync::mpsc::channel();
        first.0.observing = Some(observing);
        if host_observation_gate {
            // Pause host observation without leaving a CUDA queue gated: instrumented
            // stream synchronization can include other pending queues in the context.
            first.0.observation_resume = Some(observation_resume);
        }
        std::thread::scope(|scope| {
            let mut controller = controller;
            let a = scope.spawn(move || {
                let mut first = first;
                crate::cuda::with_context(context, || first.0.complete().map(|_| ()))
            });
            if !host_observation_gate {
                while !gate.entered.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
            observed.recv().unwrap();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut other = CompletionSend(
                    pool.submit(&source, &[window], output(1), options(1), None)
                        .unwrap()
                        .pending()
                        .unwrap(),
                );
                let availability = match pool
                    .submit(&source, &[window], output(2), options(1), None)
                    .unwrap()
                {
                    BatchSubmission::Busy(availability) => availability,
                    _ => panic!("both banks must remain reserved"),
                };
                if independent_completion {
                    pool.shutdown().unwrap();
                    availability.wait().unwrap();
                    other.0.complete().unwrap();
                    assert!(
                        !gate.released.load(Ordering::Acquire),
                        "independent completion required the safety controller"
                    );
                    assert_eq!(pool.info().unwrap().pending_banks, 1);
                } else {
                    let (observing_lanes, observed_lanes) = std::sync::mpsc::channel();
                    other.0.observing_lanes = Some(observing_lanes);
                    let other = scope.spawn(move || {
                        let mut other = other;
                        crate::cuda::with_context(context, || other.0.complete().map(|_| ()))
                    });
                    observed_lanes.recv().unwrap();
                    assert!(pool.info().unwrap().pending_banks >= 1);
                    pool.shutdown().unwrap();
                    availability.wait().unwrap();
                    gate.released.store(true, Ordering::Release);
                    other.join().unwrap().unwrap();
                }
                assert!(pool.info().unwrap().shutdown);
                assert!(matches!(
                    pool.submit(&source, &[window], output(1), options(1), None),
                    Err(Error::InvalidArgument(_))
                ));
            }));
            controller.open();
            a.join().unwrap().unwrap();
            assert!(
                !safety_release.load(Ordering::Acquire),
                "completion progress required watchdog release"
            );
            if let Err(error) = outcome {
                std::panic::resume_unwind(error);
            }
        });
        let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
        assert_eq!(oracle.len(), 98 * 130 * 4);
        let expected: Vec<_> = (2..6)
            .flat_map(|y| oracle[(y * 130 + 1) * 4..(y * 130 + 5) * 4].iter().copied())
            .collect();
        for output in &outputs[..2] {
            let mut actual = vec![0u8; 64];
            assert_eq!(cudaMemcpy(actual.as_mut_ptr().cast(), *output, 64, 2), 0);
            assert_eq!(
                actual, expected,
                "completion progress pixels differ from GDAL"
            );
        }
        drop(pool);
        drop(source);
        for output in outputs {
            assert_eq!(cudaFree(output), 0);
        }
        for stream in streams {
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }
}
