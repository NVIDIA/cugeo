// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Correctness-first conversion-only CUDA layout benchmark.

use cugeo_raster::memory::Layout;
use cugeo_raster::memory::{RasterView, RasterViewMut, Residency};
use cugeo_raster::{CudaLayoutCopyPath, CudaLayoutCopyPrepared, DataType};
use std::ffi::{c_int, c_uint, c_void};
use std::process::Command;
use std::ptr;
use std::time::Instant;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUDA_STREAM_NON_BLOCKING: c_uint = 1;

extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
    ) -> c_int;
    fn cudaMemsetAsync(
        destination: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
}

struct DeviceBuffer(*mut c_void, usize);

impl DeviceBuffer {
    fn new(bytes: usize) -> Self {
        let mut pointer = ptr::null_mut();
        check(unsafe { cudaMalloc(&mut pointer, bytes) }, "cudaMalloc");
        Self(pointer, bytes)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        let _ = unsafe { cudaFree(self.0) };
    }
}

struct Stream(*mut c_void);

impl Stream {
    fn new() -> Self {
        let mut stream = ptr::null_mut();
        check(
            unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) },
            "cudaStreamCreateWithFlags",
        );
        Self(stream)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = unsafe { cudaStreamDestroy(self.0) };
    }
}

fn check(code: c_int, name: &str) {
    assert_eq!(code, 0, "{name} failed with CUDA status {code}");
}

fn argument(name: &str, default: usize) -> usize {
    let prefix = format!("--{name}=");
    std::env::args()
        .find_map(|value| value.strip_prefix(&prefix).map(str::to_owned))
        .map_or(default, |value| {
            value.parse().expect("numeric benchmark argument")
        })
}

fn text_argument(name: &str, default: &str) -> String {
    let prefix = format!("--{name}=");
    std::env::args()
        .find_map(|value| value.strip_prefix(&prefix).map(str::to_owned))
        .unwrap_or_else(|| default.to_owned())
}

fn command_output(program: &str, arguments: &[&str]) -> String {
    Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| {
            String::from_utf8_lossy(&output.stdout)
                .trim()
                .replace('\n', " | ")
        })
        .unwrap_or_else(|| "unavailable".into())
}

fn json_string(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

#[derive(Clone, Copy)]
struct TimingSummary {
    minimum: u64,
    median: u64,
    maximum: u64,
    p05: u64,
    p95: u64,
}

fn summarize(values: &[u64]) -> TimingSummary {
    assert!(!values.is_empty());
    let mut values = values.to_vec();
    values.sort_unstable();
    let percentile = |numerator: usize| values[((values.len() - 1) * numerator + 50) / 100];
    TimingSummary {
        minimum: values[0],
        median: values[values.len() / 2],
        maximum: values[values.len() - 1],
        p05: percentile(5),
        p95: percentile(95),
    }
}

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_iteration(
    source: &DeviceBuffer,
    destination: &DeviceBuffer,
    source_oracle: &[u8],
    destination_oracle: &[u8],
    iteration: usize,
) -> (u64, u64) {
    let mut source_actual = vec![0_u8; source.1];
    let mut destination_actual = vec![0_u8; destination.1];
    check(
        unsafe {
            cudaMemcpy(
                source_actual.as_mut_ptr().cast(),
                source.0,
                source_actual.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        },
        "download source validation",
    );
    check(
        unsafe {
            cudaMemcpy(
                destination_actual.as_mut_ptr().cast(),
                destination.0,
                destination_actual.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        },
        "download destination validation",
    );
    assert_eq!(
        source_actual, source_oracle,
        "iteration {iteration} modified source pixels or padding"
    );
    assert_eq!(
        destination_actual, destination_oracle,
        "iteration {iteration} output pixels or padding differ from oracle"
    );
    (
        fingerprint(&source_actual),
        fingerprint(&destination_actual),
    )
}

fn main() {
    let width = argument("width", 4096);
    let height = argument("height", 4096);
    let bands = argument("bands", 3);
    let warmup = argument("warmup", 2);
    let iterations = argument("iterations", 11);
    let direction = text_argument("direction", "bip-to-bsq");
    assert!(
        direction == "bip-to-bsq" || direction == "bsq-to-bip",
        "direction must be bip-to-bsq or bsq-to-bip"
    );
    let bip_to_bsq = direction == "bip-to-bsq";
    assert!(width > 0 && height > 0 && bands == 3 && iterations > 0);
    check(unsafe { cudaSetDevice(0) }, "cudaSetDevice");
    let mut context = ptr::null_mut();
    check(unsafe { cuCtxGetCurrent(&mut context) }, "cuCtxGetCurrent");
    assert!(!context.is_null());
    let stream = Stream::new();

    let item = 2usize;
    let logical_bytes = width * height * bands * item;
    let bip_row = ((width * bands * item + 127) & !127) + 128;
    let bsq_row = ((width * item + 127) & !127) + 128;
    let bsq_band = bsq_row * height;
    let bip_bytes = bip_row * height;
    let bsq_bytes = bsq_band * bands;
    let mut bip_host = vec![if bip_to_bsq { 0x7a } else { 0xcd }; bip_bytes];
    let mut bsq_host = vec![if bip_to_bsq { 0xcd } else { 0x7a }; bsq_bytes];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let bits = ((row * 911 + column * 131 + band * 37) as u16).to_ne_bytes();
                let bip_offset = row * bip_row + (column * bands + band) * item;
                bip_host[bip_offset..bip_offset + item].copy_from_slice(&bits);
                let bsq_offset = band * bsq_band + row * bsq_row + column * item;
                bsq_host[bsq_offset..bsq_offset + item].copy_from_slice(&bits);
            }
        }
    }
    let (source_host, oracle): (&[u8], &[u8]) = if bip_to_bsq {
        (&bip_host, &bsq_host)
    } else {
        (&bsq_host, &bip_host)
    };
    let source_bytes = source_host.len();
    let destination_bytes = oracle.len();
    let source = DeviceBuffer::new(source_bytes);
    let destination = DeviceBuffer::new(destination_bytes);
    check(
        unsafe {
            cudaMemcpy(
                source.0,
                source_host.as_ptr().cast(),
                source_bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        },
        "upload source",
    );
    let prepared =
        CudaLayoutCopyPrepared::new(context as usize, width, height, bands, DataType::U16, None)
            .expect("prepare layout conversion");

    let mut enqueue_samples = Vec::with_capacity(iterations);
    let mut device_samples = Vec::with_capacity(iterations);
    let mut caller_samples = Vec::with_capacity(iterations);
    let mut receipts = Vec::with_capacity(iterations);
    let mut source_fingerprints = Vec::with_capacity(iterations);
    let mut destination_fingerprints = Vec::with_capacity(iterations);
    for index in 0..warmup + iterations {
        // This reset is ordered on the operation stream and included in the
        // caller boundary. CUDA-event receipt timing still covers payload only.
        let caller_started = Instant::now();
        check(
            unsafe { cudaMemsetAsync(destination.0, 0xcd, destination.1, stream.0) },
            "submit destination reset",
        );
        let source_view = unsafe {
            if bip_to_bsq {
                RasterView::from_raw(
                    source.0.cast(),
                    source.1,
                    width,
                    height,
                    bands,
                    bip_row,
                    bands * item,
                    item,
                    DataType::U16,
                    Residency::CudaDevice,
                )
            } else {
                RasterView::from_raw(
                    source.0.cast(),
                    source.1,
                    width,
                    height,
                    bands,
                    bsq_row,
                    item,
                    bsq_band,
                    DataType::U16,
                    Residency::CudaDevice,
                )
            }
        }
        .expect("source view");
        let destination_view = unsafe {
            if bip_to_bsq {
                RasterViewMut::from_raw(
                    destination.0.cast(),
                    destination.1,
                    width,
                    height,
                    bands,
                    bsq_row,
                    item,
                    bsq_band,
                    DataType::U16,
                    Residency::CudaDevice,
                )
            } else {
                RasterViewMut::from_raw(
                    destination.0.cast(),
                    destination.1,
                    width,
                    height,
                    bands,
                    bip_row,
                    bands * item,
                    item,
                    DataType::U16,
                    Residency::CudaDevice,
                )
            }
        }
        .expect("destination view");
        let mut execution = prepared
            .enqueue(source_view, destination_view, stream.0 as usize)
            .expect("enqueue conversion");
        execution.wait().expect("wait for conversion");
        let caller_ns = u64::try_from(caller_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let receipt = execution.receipt();
        assert_eq!(receipt.logical_bytes(), logical_bytes);
        assert_eq!(receipt.output_bytes(), logical_bytes);
        assert_eq!(receipt.copy_bytes(), logical_bytes);
        assert_eq!(receipt.conversion_bytes(), logical_bytes);
        assert_eq!(receipt.device_to_device_copy_bytes(), logical_bytes);
        assert_eq!(receipt.allocation_count(), 0);
        assert_eq!(receipt.allocated_bytes(), 0);
        assert_eq!(
            receipt.source_layout(),
            if bip_to_bsq {
                Layout::PitchedBip
            } else {
                Layout::PitchedBsq
            }
        );
        assert_eq!(
            receipt.destination_layout(),
            if bip_to_bsq {
                Layout::PitchedBsq
            } else {
                Layout::PitchedBip
            }
        );
        assert_eq!(
            receipt.path(),
            if bip_to_bsq {
                CudaLayoutCopyPath::BipToBsq3
            } else {
                CudaLayoutCopyPath::BsqToBip3
            }
        );
        assert!(receipt.device_complete());
        let (source_fingerprint, destination_fingerprint) =
            validate_iteration(&source, &destination, source_host, oracle, index);
        if index >= warmup {
            enqueue_samples.push(receipt.enqueue_time_ns());
            device_samples.push(receipt.device_execution_time_ns().expect("device timing"));
            caller_samples.push(caller_ns);
            receipts.push(receipt.explain_json());
            source_fingerprints.push(format!("{source_fingerprint:016x}"));
            destination_fingerprints.push(format!("{destination_fingerprint:016x}"));
        }
    }

    let revision = command_output("git", &["rev-parse", "HEAD"]);
    let dirty = command_output("git", &["status", "--porcelain"]);
    let lock_hash = command_output("sha256sum", &["Cargo.lock"]);
    let rust = command_output("rustc", &["--version"]);
    let nvcc = command_output("/usr/local/cuda-13.1/bin/nvcc", &["--version"]);
    let gpu = command_output(
        "nvidia-smi",
        &[
            "--query-gpu=name,uuid,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
    );
    let enqueue = summarize(&enqueue_samples);
    let device = summarize(&device_samples);
    let caller = summarize(&caller_samples);
    println!(
        concat!(
            "{{\"schema_version\":1,\"status\":\"measured-correct\",",
            "\"qualification\":\"conversion-only-not-raster-io\",",
            "\"revision\":{},\"dirty_state\":{},\"cargo_lock_sha256\":{},",
            "\"rust\":{},\"nvcc\":{},\"gpu\":{},\"compiled_sms\":{},",
            "\"operation\":{},\"dtype\":\"uint16\",",
            "\"generator\":\"u16(row*911+column*131+band*37) mod 65536\",",
            "\"cache_policy\":\"device-resident-source\",",
            "\"power_clock_state\":\"uncontrolled\",",
            "\"width\":{},\"height\":{},\"bands\":{},",
            "\"source_layout\":{},\"destination_layout\":{},",
            "\"cuda_specialization_route\":{},",
            "\"source_row_pitch_bytes\":{},\"destination_row_pitch_bytes\":{},",
            "\"destination_band_stride_bytes\":{},\"logical_bytes\":{},",
            "\"output_bytes\":{},\"copy_bytes\":{},\"conversion_bytes\":{},",
            "\"source_allocation_bytes\":{},\"destination_allocation_bytes\":{},",
            "\"source_padding_bytes_per_row\":{},",
            "\"destination_padding_bytes_per_band_row\":{},",
            "\"operation_allocation_count\":0,",
            "\"operation_allocated_bytes\":0,\"h2d_bytes_timed\":0,\"d2h_bytes_timed\":0,",
            "\"d2d_bytes\":{},\"warmup\":{},\"iterations\":{},",
            "\"validation_frequency\":\"every warmup and measured iteration\",",
            "\"validated\":\"source pixels+padding and destination pixels+padding\",",
            "\"timing_boundaries\":{{\"enqueue\":\"native submission only\",",
            "\"device\":\"CUDA events around payload operation\",",
            "\"caller\":\"async destination reset submission through layout-copy completion\"}},",
            "\"enqueue_ns\":{:?},\"device_execution_ns\":{:?},\"caller_ns\":{:?},",
            "\"enqueue_median_ns\":{},\"device_execution_median_ns\":{},",
            "\"caller_median_ns\":{},",
            "\"enqueue_minimum_ns\":{},\"enqueue_maximum_ns\":{},",
            "\"enqueue_p05_ns\":{},\"enqueue_p95_ns\":{},",
            "\"enqueue_p95_minus_p05_ns\":{},",
            "\"device_execution_minimum_ns\":{},\"device_execution_maximum_ns\":{},",
            "\"device_execution_p05_ns\":{},\"device_execution_p95_ns\":{},",
            "\"device_execution_p95_minus_p05_ns\":{},",
            "\"caller_minimum_ns\":{},\"caller_maximum_ns\":{},",
            "\"caller_p05_ns\":{},\"caller_p95_ns\":{},",
            "\"caller_p95_minus_p05_ns\":{},",
            "\"percentile_method\":\"nearest sorted sample\",",
            "\"receipt_observations\":[{}],",
            "\"source_fnv1a64_observations\":{:?},",
            "\"destination_fnv1a64_observations\":{:?},",
            "\"oracle_fnv1a64\":\"{:016x}\"}}"
        ),
        json_string(&revision),
        json_string(&dirty),
        json_string(&lock_hash),
        json_string(&rust),
        json_string(&nvcc),
        json_string(&gpu),
        json_string(&std::env::var("CUGEO_RASTER_CUDA_ARCHS").unwrap_or_else(|_| "75,89".into())),
        json_string(&direction),
        width,
        height,
        bands,
        json_string(if bip_to_bsq {
            "pitched-bip"
        } else {
            "pitched-bsq"
        }),
        json_string(if bip_to_bsq {
            "pitched-bsq"
        } else {
            "pitched-bip"
        }),
        json_string(if bip_to_bsq {
            "cuda-bip-to-bsq-c3"
        } else {
            "cuda-bsq-to-bip-c3"
        }),
        if bip_to_bsq { bip_row } else { bsq_row },
        if bip_to_bsq { bsq_row } else { bip_row },
        if bip_to_bsq { bsq_band } else { item },
        logical_bytes,
        logical_bytes,
        logical_bytes,
        logical_bytes,
        source_bytes,
        destination_bytes,
        if bip_to_bsq {
            bip_row - width * bands * item
        } else {
            bsq_row - width * item
        },
        if bip_to_bsq {
            bsq_row - width * item
        } else {
            bip_row - width * bands * item
        },
        logical_bytes,
        warmup,
        iterations,
        enqueue_samples,
        device_samples,
        caller_samples,
        enqueue.median,
        device.median,
        caller.median,
        enqueue.minimum,
        enqueue.maximum,
        enqueue.p05,
        enqueue.p95,
        enqueue.p95 - enqueue.p05,
        device.minimum,
        device.maximum,
        device.p05,
        device.p95,
        device.p95 - device.p05,
        caller.minimum,
        caller.maximum,
        caller.p05,
        caller.p95,
        caller.p95 - caller.p05,
        receipts.join(","),
        source_fingerprints,
        destination_fingerprints,
        fingerprint(&oracle),
    );
}
