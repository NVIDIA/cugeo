// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn zlib(payload: &[u8]) -> Vec<u8> {
    let mut stream = vec![0x78, 0x9c];
    stream.extend_from_slice(payload);
    stream.extend_from_slice(&[0, 0, 0, 1]);
    stream
}

#[test]
fn zlib_header_checks_method_window_fcheck_and_dictionary() {
    assert_eq!(inspect_zlib(&zlib(&[3, 0])), (CODE_OK, 1));
    let mut bad_check = zlib(&[3, 0]);
    bad_check[1] ^= 1;
    assert_eq!(inspect_zlib(&bad_check).0, CODE_ZLIB_HEADER_INVALID);
    let mut dictionary = zlib(&[3, 0]);
    dictionary[1] = 0xbb;
    assert_eq!(((0x78_u16 << 8) | 0xbb) % 31, 0);
    assert_eq!(inspect_zlib(&dictionary).0, CODE_ZLIB_HEADER_INVALID);
    let mut method = zlib(&[3, 0]);
    method[0] = 0x79;
    assert_eq!(inspect_zlib(&method).0, CODE_ZLIB_HEADER_INVALID);
    assert_eq!(
        inspect_zlib(&[0x78, 0x9c, 0, 0, 0, 1]).0,
        CODE_STREAM_TOO_SHORT
    );
}

#[test]
fn status_codes_round_trip() {
    for status in [
        DeflateTiffStatus::Completed,
        DeflateTiffStatus::ZlibHeaderInvalid,
        DeflateTiffStatus::StreamTooShort,
        DeflateTiffStatus::DecompressFailed,
        DeflateTiffStatus::SizeMismatch,
        DeflateTiffStatus::ChecksumMismatch,
    ] {
        assert_eq!(DeflateTiffStatus::from_code(status.code()).unwrap(), status);
    }
    assert!(DeflateTiffStatus::from_code(99).is_err());
}

#[test]
fn raw_scratch_allocation_failure_preserves_error_class_and_empty_owner() {
    for residency in [Residency::PinnedHost, Residency::CudaDevice] {
        let mut scratch = ScratchBuffer::empty(residency);
        INJECT_ALLOCATION_STATUS.with(|status| status.set(2));
        assert!(matches!(
            scratch.allocate(1, None, 0, "scratch"),
            Err(Error::ResourceLimit(_))
        ));
        assert!(scratch.pointer.is_null());
        assert_eq!(scratch.bytes, 0);
        INJECT_ALLOCATION_STATUS.with(|status| status.set(999));
        assert!(matches!(
            scratch.allocate(1, None, 0, "scratch"),
            Err(Error::Cuda(_))
        ));
        assert!(scratch.pointer.is_null());
        assert_eq!(scratch.bytes, 0);
    }
}

mod gpu {
    use super::super::*;
    use crate::memory_resource::{
        MemoryCallbacks, MemoryResourceKind, MemoryResourceOptions, PreallocatedMemory,
    };
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::mpsc;

    use crate::codec_test_support::{DeviceAllocation, TestStream};

    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
        #[link_name = "cuCtxCreate_v2"]
        fn cuCtxCreate(context: *mut *mut c_void, flags: c_uint, device: c_int) -> c_int;
        #[link_name = "cuCtxDestroy_v2"]
        fn cuCtxDestroy(context: *mut c_void) -> c_int;
        fn cuStreamCreate(stream: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cuStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuMemHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int;
        #[link_name = "cuMemHostGetDevicePointer_v2"]
        fn cuMemHostGetDevicePointer(device: *mut u64, host: *mut c_void, flags: c_uint) -> c_int;
        #[link_name = "cuStreamWaitValue32_v2"]
        fn cuStreamWaitValue32(
            stream: *mut c_void,
            address: u64,
            value: u32,
            flags: c_uint,
        ) -> c_int;
        fn cuMemFreeHost(pointer: *mut c_void) -> c_int;
    }

    const SLOW_SIDE: usize = 1024;

    struct DeviceBuffer(DeviceAllocation);

    impl DeviceBuffer {
        fn new(bytes: usize) -> Self {
            Self(DeviceAllocation::new(bytes))
        }

        fn view(&mut self, width: usize, height: usize) -> NativeDeviceRasterMut<'_> {
            unsafe {
                NativeDeviceRasterMut::from_raw(
                    self.0.pointer.cast(),
                    self.0.bytes,
                    width,
                    height,
                    1,
                    width * 2,
                    2,
                    2,
                    crate::tiff::NativeSampleType::U16,
                )
            }
            .unwrap()
        }

        fn pixels(&self) -> Vec<u16> {
            let mut bytes = vec![0_u8; self.0.bytes];
            self.0.copy_to(&mut bytes);
            bytes
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect()
        }
    }

    struct HostAllocation(*mut c_void);

    impl Drop for HostAllocation {
        fn drop(&mut self) {
            assert_eq!(unsafe { cudaFreeHost(self.0) }, 0);
        }
    }

    /// Holds all later work on a stream until the test opens the gate.
    ///
    /// The stream waits on a device-mapped host word. `claim` and the
    /// watchdog race for the right to open it, so a successful claim
    /// proves the gate was still closed when it was made. The watchdog
    /// opens the gate after 30 s so a blocked host call returns and the
    /// test fails instead of hanging.
    struct StreamGate {
        stream: *mut c_void,
        word: *mut c_void,
        claimed: Arc<AtomicBool>,
        stop: Option<mpsc::Sender<()>>,
        watchdog: Option<std::thread::JoinHandle<()>>,
    }

    impl StreamGate {
        const DEVICEMAP: c_uint = 2;
        const WAIT_GEQ: c_uint = 0;

        fn new(stream: *mut c_void) -> Self {
            let mut word = ptr::null_mut();
            assert_eq!(unsafe { cuMemHostAlloc(&mut word, 4, Self::DEVICEMAP) }, 0);
            unsafe { (*(word as *const AtomicU32)).store(0, Ordering::SeqCst) };
            let mut device = 0u64;
            assert_eq!(
                unsafe { cuMemHostGetDevicePointer(&mut device, word, 0) },
                0
            );
            assert_eq!(
                unsafe { cuStreamWaitValue32(stream, device, 1, Self::WAIT_GEQ) },
                0
            );
            let claimed = Arc::new(AtomicBool::new(false));
            let (stop, stopped) = mpsc::channel::<()>();
            let watchdog = {
                let claimed = Arc::clone(&claimed);
                let word = word as usize;
                std::thread::spawn(move || {
                    if stopped
                        .recv_timeout(std::time::Duration::from_secs(30))
                        .is_err()
                        && !claimed.swap(true, Ordering::SeqCst)
                    {
                        unsafe { (*(word as *const AtomicU32)).store(1, Ordering::SeqCst) };
                    }
                })
            };
            Self {
                stream,
                word,
                claimed,
                stop: Some(stop),
                watchdog: Some(watchdog),
            }
        }

        fn claim(&self) -> bool {
            !self.claimed.swap(true, Ordering::SeqCst)
        }

        fn open(&self) {
            unsafe { (*(self.word as *const AtomicU32)).store(1, Ordering::SeqCst) };
        }
    }

    impl Drop for StreamGate {
        fn drop(&mut self) {
            drop(self.stop.take());
            self.watchdog.take().unwrap().join().unwrap();
            self.claim();
            self.open();
            assert_eq!(unsafe { crate::cuda::synchronize(self.stream) }, 0);
            assert_eq!(unsafe { cuMemFreeHost(self.word) }, 0);
        }
    }

    unsafe extern "C" fn no_retain(_owner: *mut c_void) {}

    unsafe extern "C" fn host_alloc(
        _owner: *mut c_void,
        _context: usize,
        _device: i32,
        _residency: u32,
        bytes: usize,
        _alignment: usize,
        _stream: usize,
        output: *mut *mut c_void,
    ) -> u32 {
        let status = unsafe { cudaHostAlloc(output, bytes, 0) };
        if status != 0 {
            unsafe { *output = ptr::null_mut() };
        }
        status as u32
    }

    unsafe extern "C" fn host_free(
        _owner: *mut c_void,
        _context: usize,
        _device: i32,
        _residency: u32,
        pointer: *mut c_void,
        _bytes: usize,
        _alignment: usize,
        _stream: usize,
    ) -> u32 {
        unsafe { cudaFreeHost(pointer) as u32 }
    }

    fn options(
        kind: MemoryResourceKind,
        residency: Residency,
        context: usize,
        _stream: usize,
        capacity: usize,
    ) -> MemoryResourceOptions {
        unsafe { MemoryResourceOptions::new(kind, residency, context, 0, 256, capacity, 64) }
            .unwrap()
    }

    /// One 1024 x 1024 Deflate tile that nvCOMP inflates serially for
    /// long enough to observe a pending batch from the host, written to a
    /// temporary file named for the calling test, since tests share one
    /// process and run in parallel.
    fn slow_tiff(test: &str) -> (std::path::PathBuf, Vec<u16>) {
        let mut state = 387_u32;
        let pixels: Vec<u16> = (0..SLOW_SIDE * SLOW_SIDE)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (row, column) = (index / SLOW_SIDE, index % SLOW_SIDE);
                ((row + column) * 7 + (state >> 26) as usize) as u16
            })
            .collect();
        let raw: Vec<u8> = pixels
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let stream = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
        let side = SLOW_SIDE as u32;
        let entries: [(u16, u16, u32); 13] = [
            (256, 4, side),
            (257, 4, side),
            (258, 3, 16),
            (259, 3, 8),
            (262, 3, 1),
            (277, 3, 1),
            (284, 3, 1),
            (317, 3, 1),
            (322, 4, side),
            (323, 4, side),
            (324, 4, 8),
            (325, 4, stream.len() as u32),
            (339, 3, 1),
        ];
        let mut file = b"II".to_vec();
        file.extend_from_slice(&42_u16.to_le_bytes());
        file.extend_from_slice(&(8 + stream.len() as u32).to_le_bytes());
        file.extend_from_slice(&stream);
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, kind, value) in entries {
            file.extend_from_slice(&tag.to_le_bytes());
            file.extend_from_slice(&kind.to_le_bytes());
            file.extend_from_slice(&1_u32.to_le_bytes());
            if kind == 3 {
                file.extend_from_slice(&(value as u16).to_le_bytes());
                file.extend_from_slice(&[0, 0]);
            } else {
                file.extend_from_slice(&value.to_le_bytes());
            }
        }
        file.extend_from_slice(&0_u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!(
            "cugeo-raster-nvcomp-{test}-{}.tif",
            std::process::id()
        ));
        std::fs::write(&path, file).unwrap();
        (path, pixels)
    }

    fn submit(
        reader: &mut DeflateTiffReader,
        source: &RasterSource,
        destination: &mut DeviceBuffer,
    ) -> DeflateTiffPending {
        let mut requests = [DeflateTiffRequest {
            source,
            image_index: 0,
            window: Window::new(0, 0, SLOW_SIDE, SLOW_SIDE).unwrap(),
            destination: destination.view(SLOW_SIDE, SLOW_SIDE),
        }];
        unsafe { reader.submit_many(&mut requests) }.unwrap()
    }

    /// A device-synchronizing call such as `cudaFree` on another test
    /// thread waits for the closed gate while it holds a runtime lock the
    /// timed submission needs, so the check runs in a child process whose
    /// CUDA context no other test uses.
    #[test]
    #[ignore = "requires a visible GPU and nvCOMP 6"]
    fn every_pinned_resource_kind_keeps_submission_asynchronous() {
        const CHILD: &str = "CUGEO_RASTER_NVCOMP_ASYNCHRONOUS_SUBMISSION_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return submission_is_asynchronous_for_every_pinned_resource_kind();
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "nvcomp_deflate::tests::gpu::every_pinned_resource_kind_keeps_submission_asynchronous",
                "--ignored",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "child {}\n{stdout}\n{stderr}",
            output.status
        );
    }

    fn submission_is_asynchronous_for_every_pinned_resource_kind() {
        assert_eq!(unsafe { cudaSetDevice(0) }, 0);
        let stream = TestStream::non_blocking();
        let context = crate::cuda::current_context().unwrap();
        let (path, expected) = slow_tiff("asynchronous-submission");
        let source = RasterSource::open(&path).unwrap();
        let capacity = 64 << 20;
        let mut staging = ptr::null_mut();
        assert_eq!(unsafe { cudaHostAlloc(&mut staging, capacity, 0) }, 0);
        let staging = HostAllocation(staging);
        let pool = MemoryResource::cuda_async_pool(options(
            MemoryResourceKind::CudaAsyncPool,
            Residency::PinnedHost,
            context,
            stream.raw(),
            capacity,
        ))
        .unwrap();
        let preallocated = unsafe {
            MemoryResource::preallocated(
                options(
                    MemoryResourceKind::Preallocated,
                    Residency::PinnedHost,
                    context,
                    stream.raw(),
                    capacity,
                ),
                PreallocatedMemory {
                    data: staging.0,
                    extent_bytes: capacity,
                    allocation_alignment: 256,
                    owner: staging.0,
                    retain: no_retain,
                    release: no_retain,
                },
            )
        }
        .unwrap();
        let callbacks = unsafe {
            MemoryResource::callbacks(
                options(
                    MemoryResourceKind::Callback,
                    Residency::PinnedHost,
                    context,
                    stream.raw(),
                    capacity,
                ),
                MemoryCallbacks {
                    owner: staging.0,
                    retain: no_retain,
                    release: no_retain,
                    allocate: host_alloc,
                    free: host_free,
                },
            )
        }
        .unwrap();
        let mut outputs: Vec<DeviceBuffer> = (0..3)
            .map(|_| DeviceBuffer::new(SLOW_SIDE * SLOW_SIDE * 2))
            .collect();
        for (name, resource) in [
            ("cuda-async-pool", pool),
            ("preallocated", preallocated),
            ("callback", callbacks),
        ] {
            let mut reader = unsafe {
                DeflateTiffReader::new(DeflateTiffReaderOptions {
                    stream: stream.raw(),
                    pinned_resource: Some(resource.clone()),
                    ..Default::default()
                })
            }
            .unwrap();
            let (first, rest) = outputs.split_at_mut(1);
            let (second, third) = rest.split_at_mut(1);
            let mut warm_first = submit(&mut reader, &source, &mut first[0]);
            let mut warm_second = submit(&mut reader, &source, &mut second[0]);
            warm_first.close().unwrap();
            warm_second.close().unwrap();
            let gate = StreamGate::new(stream.0);
            let mut timed = submit(&mut reader, &source, &mut third[0]);
            assert!(
                gate.claim(),
                "{name}: submission waited for the gated stream"
            );
            // Open the gate before asserting: unwinding drops the batch,
            // and dropping it waits for the stream.
            let behind_gate = timed.query();
            gate.open();
            assert!(
                matches!(behind_gate, Ok(false)),
                "{name}: the batch completed behind a closed gate: {behind_gate:?}"
            );
            let receipt = timed.complete().unwrap().clone();
            assert!(
                receipt.bank_reused,
                "{name}: the timed batch allocated staging"
            );
            assert_eq!(
                receipt.pinned_resource.unwrap().kind,
                resource.info().unwrap().kind
            );
            timed.close().unwrap();
            drop(reader);
            assert_eq!(third[0].pixels(), expected, "{name}");
        }
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires a visible GPU and nvCOMP 6"]
    fn a_resource_closes_once_the_reader_and_its_last_batch_are_dropped() {
        assert_eq!(unsafe { cudaSetDevice(0) }, 0);
        let stream = TestStream::non_blocking();
        let context = crate::cuda::current_context().unwrap();
        let (path, expected) = slow_tiff("resource-close");
        let source = RasterSource::open(&path).unwrap();
        let mut device = MemoryResource::cuda_async_pool(options(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context,
            stream.raw(),
            64 << 20,
        ))
        .unwrap();
        // Driver-freed staging would synchronize the device on teardown,
        // so both residencies come from resources.
        let mut pinned = MemoryResource::cuda_async_pool(options(
            MemoryResourceKind::CudaAsyncPool,
            Residency::PinnedHost,
            context,
            stream.raw(),
            64 << 20,
        ))
        .unwrap();
        let mut outputs: Vec<DeviceBuffer> = (0..2)
            .map(|_| DeviceBuffer::new(SLOW_SIDE * SLOW_SIDE * 2))
            .collect();
        let (first, second) = outputs.split_at_mut(1);
        let mut reader = unsafe {
            DeflateTiffReader::new(DeflateTiffReaderOptions {
                stream: stream.raw(),
                device_resource: Some(device.clone()),
                pinned_resource: Some(pinned.clone()),
                ..Default::default()
            })
        }
        .unwrap();
        let mut pending = submit(&mut reader, &source, &mut first[0]);
        drop(reader);
        pending.complete().unwrap();
        let mut other = unsafe {
            DeflateTiffReader::new(DeflateTiffReaderOptions {
                stream: stream.raw(),
                ..Default::default()
            })
        }
        .unwrap();
        let mut busy = submit(&mut other, &source, &mut second[0]);
        assert!(
            !busy.query().unwrap(),
            "the busy batch finished before teardown"
        );
        // The last owner of the resource's allocations frees them behind
        // the busy batch on the shared stream.
        pending.close().unwrap();
        drop(pending);
        device.close().unwrap();
        pinned.close().unwrap();
        busy.close().unwrap();
        drop(other);
        assert_eq!(first[0].pixels(), expected);
        assert_eq!(second[0].pixels(), expected);
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires a visible GPU and nvCOMP 6"]
    fn closed_and_foreign_context_resources_are_invalid_arguments() {
        assert_eq!(unsafe { cudaSetDevice(0) }, 0);
        let stream = TestStream::non_blocking();
        let context = crate::cuda::current_context().unwrap();
        let mut closed = MemoryResource::cuda_async_pool(options(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context,
            stream.raw(),
            1 << 20,
        ))
        .unwrap();
        closed.close().unwrap();
        let reader = unsafe {
            DeflateTiffReader::new(DeflateTiffReaderOptions {
                stream: stream.raw(),
                device_resource: Some(closed),
                ..Default::default()
            })
        };
        assert!(
            matches!(reader, Err(Error::InvalidArgument(ref message)) if message.contains("closed")),
            "{:?}",
            reader.err()
        );

        let mut foreign_context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxCreate(&mut foreign_context, 0, 0) }, 0);
        let mut foreign_stream = ptr::null_mut();
        assert_eq!(unsafe { cuStreamCreate(&mut foreign_stream, 1) }, 0);
        let mut foreign = MemoryResource::cuda_async_pool(options(
            MemoryResourceKind::CudaAsyncPool,
            Residency::PinnedHost,
            foreign_context as usize,
            foreign_stream as usize,
            1 << 20,
        ))
        .unwrap();
        assert_eq!(unsafe { cuCtxSetCurrent(context as *mut c_void) }, 0);
        let reader = unsafe {
            DeflateTiffReader::new(DeflateTiffReaderOptions {
                stream: stream.raw(),
                pinned_resource: Some(foreign.clone()),
                ..Default::default()
            })
        };
        assert!(
            matches!(reader, Err(Error::InvalidArgument(ref message)) if message.contains("another CUDA context")),
            "{:?}",
            reader.err()
        );
        assert_eq!(unsafe { cuCtxSetCurrent(foreign_context) }, 0);
        foreign.close().unwrap();
        assert_eq!(unsafe { cuStreamDestroy(foreign_stream) }, 0);
        assert_eq!(unsafe { cuCtxDestroy(foreign_context) }, 0);
        assert_eq!(unsafe { cuCtxSetCurrent(context as *mut c_void) }, 0);
    }
}
