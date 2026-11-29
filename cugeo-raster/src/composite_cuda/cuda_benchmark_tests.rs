// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
}

struct BenchmarkBuffer {
    pointer: *mut c_void,
    bytes: usize,
}

impl BenchmarkBuffer {
    fn new(bytes: usize) -> Self {
        let mut pointer = ptr::null_mut();
        assert_eq!(unsafe { cudaMalloc(&mut pointer, bytes) }, 0);
        assert!(!pointer.is_null());
        Self { pointer, bytes }
    }

    fn copy_from_host(&self, input: &[u8], stream: *mut c_void) {
        assert_eq!(input.len(), self.bytes);
        assert_eq!(
            unsafe {
                cudaMemcpyAsync(
                    self.pointer,
                    input.as_ptr().cast(),
                    input.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            0
        );
        assert_eq!(unsafe { cuda::synchronize(stream) }, 0);
    }

    fn copy_to_host(&self, stream: *mut c_void) -> Vec<u8> {
        let mut output = vec![0_u8; self.bytes];
        assert_eq!(
            unsafe {
                cudaMemcpyAsync(
                    output.as_mut_ptr().cast(),
                    self.pointer,
                    self.bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            },
            0
        );
        assert_eq!(unsafe { cuda::synchronize(stream) }, 0);
        output
    }
}

impl Drop for BenchmarkBuffer {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = cudaFree(self.pointer);
            }
        }
    }
}

struct BenchmarkStream(*mut c_void);

impl BenchmarkStream {
    fn new() -> Self {
        let mut stream = ptr::null_mut();
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
        assert!(!stream.is_null());
        Self(stream)
    }
}

impl Drop for BenchmarkStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cudaStreamDestroy(self.0);
            }
        }
    }
}

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_CUDA_BENCHMARK=1 and a CUDA device"]
fn benchmark_pitched_bip_specialized_against_identical_layout_generic_reference() {
    if std::env::var_os("CUGEO_RASTER_RUN_CUDA_BENCHMARK").is_none() {
        eprintln!("set CUGEO_RASTER_RUN_CUDA_BENCHMARK=1 to run the CUDA dispatch benchmark");
        return;
    }
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { crate::cuda::current_context_raw(&mut context) }, 0);
    assert!(!context.is_null());

    let width = 2048usize;
    let height = 1024usize;
    let bands = 8usize;
    let element = std::mem::size_of::<f32>();
    let tile = CompositeTile::new(0, 0, width, height);
    let plan = Arc::new(
        CompositePlan::new(
            GridSchema::new(
                width,
                height,
                bands,
                DataType::F32,
                [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                None,
            )
            .unwrap(),
            RasterSchema::new(bands, DataType::F32).unwrap(),
            Reducer::first_valid(bands, DataType::F32, 0.0).unwrap(),
            CompositePolicy::default(),
            OutputProducts::default(),
        )
        .unwrap(),
    );
    let prepared = CompositePrepared::new(Arc::clone(&plan), context as usize).unwrap();
    let state_layout = prepared.state_layout(tile).unwrap();
    let scratch_layout = prepared.scratch_layout(tile).unwrap();
    let state = BenchmarkBuffer::new(state_layout.bytes);
    let scratch = BenchmarkBuffer::new(scratch_layout.bytes);
    let validity = BenchmarkBuffer::new((width * height).div_ceil(8));
    let status = BenchmarkBuffer::new(width * height);
    let count = BenchmarkBuffer::new(width * height * std::mem::size_of::<u64>());
    let stream = BenchmarkStream::new();

    let row_stride = width * bands * element + 128;
    let pixel_stride = bands * element;
    let band_stride = element;
    {
        let value_bytes = (height - 1) * row_stride
            + (width - 1) * pixel_stride
            + (bands - 1) * band_stride
            + element;
        let source = BenchmarkBuffer::new(value_bytes);
        let mut source_seed = vec![0xa5_u8; value_bytes];
        for row in 0..height {
            for column in 0..width {
                for band in 0..bands {
                    let logical = (row * width + column) * bands + band;
                    let value = ((logical % 65_521) + 1) as f32;
                    let offset = row * row_stride + column * pixel_stride + band * band_stride;
                    source_seed[offset..offset + element].copy_from_slice(&value.to_ne_bytes());
                }
            }
        }
        source.copy_from_host(&source_seed, stream.0);
        let output_values = BenchmarkBuffer::new(value_bytes);
        let candidate = unsafe {
            CudaCandidate::from_raw(
                source.pointer,
                source.bytes,
                row_stride,
                pixel_stride,
                band_stride,
                Provenance::new(1, 1, 0),
            )
        };
        let output = CudaOutput {
            values: output_values.pointer,
            values_extent: output_values.bytes,
            value_row_stride: row_stride,
            value_pixel_stride: pixel_stride,
            value_band_stride: band_stride,
            validity: validity.pointer.cast(),
            validity_extent: validity.bytes,
            status: status.pointer.cast(),
            status_extent: status.bytes,
            count: count.pointer.cast(),
            count_extent: count.bytes,
            scene_id: ptr::null_mut(),
            scene_id_extent: 0,
            timestamp: ptr::null_mut(),
            timestamp_extent: 0,
            scene_ordinal: ptr::null_mut(),
            scene_ordinal_extent: 0,
            selected_key: ptr::null_mut(),
            selected_key_extent: 0,
            uncertainty: ptr::null_mut(),
            uncertainty_extent: 0,
        };
        let source_before = source.copy_to_host(stream.0);
        let run = |generic_reference: bool| {
            let mut session = unsafe {
                prepared
                    .begin_with_scratch(
                        tile,
                        state.pointer,
                        state.bytes,
                        scratch.pointer,
                        scratch.bytes,
                        stream.0 as usize,
                    )
                    .unwrap()
            };
            assert_eq!(unsafe { cuda::synchronize(stream.0) }, 0);
            let mut start = ptr::null_mut();
            let mut stop = ptr::null_mut();
            assert_eq!(unsafe { cudaEventCreateWithFlags(&mut start, 0) }, 0);
            assert_eq!(unsafe { cudaEventCreateWithFlags(&mut stop, 0) }, 0);
            assert_eq!(unsafe { cudaEventRecord(start, stream.0) }, 0);
            unsafe {
                if generic_reference {
                    session.accumulate_generic_reference(&candidate).unwrap();
                } else {
                    session.accumulate(&candidate).unwrap();
                }
            }
            assert_eq!(unsafe { cudaEventRecord(stop, stream.0) }, 0);
            assert_eq!(unsafe { cudaEventSynchronize(stop) }, 0);
            let mut milliseconds = 0.0f32;
            assert_eq!(
                unsafe { cudaEventElapsedTime(&mut milliseconds, start, stop) },
                0
            );
            assert_eq!(unsafe { cudaEventDestroy(start) }, 0);
            assert_eq!(unsafe { cudaEventDestroy(stop) }, 0);
            let elapsed = (f64::from(milliseconds) * 1_000_000.0).round() as u64;
            let route = session.dispatch_receipt().last_source.unwrap().route;
            let mut execution = unsafe { session.finalize(&output).unwrap() };
            execution.wait().unwrap();
            execution.release().unwrap();
            unsafe { session.release().unwrap() };
            let output_snapshot = (
                output_values.copy_to_host(stream.0),
                validity.copy_to_host(stream.0),
                status.copy_to_host(stream.0),
                count.copy_to_host(stream.0),
            );
            (elapsed, route, output_snapshot)
        };

        for _ in 0..3 {
            let (_, _, generic_output) = run(true);
            let (_, _, specialized_output) = run(false);
            assert_eq!(generic_output, specialized_output);
        }
        let mut generic = Vec::with_capacity(20);
        let mut specialized = Vec::with_capacity(20);
        for index in 0..20 {
            let (generic_result, specialized_result) = if index % 2 == 0 {
                (run(true), run(false))
            } else {
                let specialized = run(false);
                let generic = run(true);
                (generic, specialized)
            };
            let (generic_ns, generic_route, generic_output) = generic_result;
            let (specialized_ns, specialized_route, specialized_output) = specialized_result;
            assert_eq!(generic_output, specialized_output);
            assert_eq!(generic_route, CompositeDispatchRoute::CudaBipGeneric);
            assert_eq!(
                specialized_route,
                CompositeDispatchRoute::CudaBipSpecialized
            );
            generic.push(generic_ns);
            specialized.push(specialized_ns);
        }
        assert_eq!(source.copy_to_host(stream.0), source_before);
        let generic_samples = generic.clone();
        let specialized_samples = specialized.clone();
        generic.sort_unstable();
        specialized.sort_unstable();
        let generic_median = generic[generic.len() / 2];
        let specialized_median = specialized[specialized.len() / 2];
        let speedup = generic_median as f64 / specialized_median as f64;
        eprintln!(
            "composite_dispatch_benchmark layout=pitched_bip dtype=f32 bands=8 pixels={} row_stride={row_stride} protocol=cuda_events_alternating_ab_ba generic_samples_ns={generic_samples:?} specialized_samples_ns={specialized_samples:?} generic_median_ns={generic_median} specialized_median_ns={specialized_median} observed_ratio={speedup:.4} git_revision={} cargo_lock_sha256={} tree_state={} compiled_sm={}",
            width * height,
            std::env::var("CUGEO_RASTER_BENCH_REVISION").unwrap_or_else(|_| "unknown".into()),
            std::env::var("CUGEO_RASTER_BENCH_CARGO_LOCK_SHA256").unwrap_or_else(|_| "unknown".into()),
            std::env::var("CUGEO_RASTER_BENCH_WORKTREE_STATE").unwrap_or_else(|_| "unknown".into()),
            std::env::var("CUGEO_RASTER_BENCH_COMPILED_SM").unwrap_or_else(|_| "unknown".into()),
        );
    }
}
