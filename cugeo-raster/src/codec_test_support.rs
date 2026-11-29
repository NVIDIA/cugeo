// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only streams and device allocations shared by CUDA qualifications.
//! Decode-to-affine qualifications also share fixture and GDAL oracle checks here.

use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

const CUDA_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

extern "C" {
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    pub(crate) fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    pub(crate) fn cudaFree(pointer: *mut c_void) -> c_int;
    pub(crate) fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
    ) -> c_int;
}

/// Assert that a CUDA runtime call returned status 0.
pub(crate) fn cuda_ok(status: c_int, operation: &str) {
    assert_eq!(status, 0, "{operation} failed with CUDA status {status}");
}

/// An owned non-blocking CUDA stream of the current device.
pub(crate) struct TestStream(pub(crate) *mut c_void);

impl TestStream {
    pub(crate) fn non_blocking() -> Self {
        let mut stream = ptr::null_mut();
        cuda_ok(
            unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) },
            "cudaStreamCreateWithFlags",
        );
        assert!(!stream.is_null());
        Self(stream)
    }

    pub(crate) fn raw(&self) -> usize {
        self.0 as usize
    }
}

impl Drop for TestStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            cuda_ok(unsafe { cudaStreamDestroy(self.0) }, "cudaStreamDestroy");
        }
    }
}

/// An owned `cudaMalloc` allocation of `bytes` bytes.
pub(crate) struct DeviceAllocation {
    pub(crate) pointer: *mut c_void,
    pub(crate) bytes: usize,
}

impl DeviceAllocation {
    pub(crate) fn new(bytes: usize) -> Self {
        let mut pointer = ptr::null_mut();
        cuda_ok(unsafe { cudaMalloc(&mut pointer, bytes) }, "cudaMalloc");
        assert!(!pointer.is_null());
        Self { pointer, bytes }
    }

    /// Copy every byte to `destination`, which has exactly `bytes` bytes, with
    /// a synchronous device-to-host `cudaMemcpy`.
    pub(crate) fn copy_to(&self, destination: &mut [u8]) {
        assert_eq!(destination.len(), self.bytes);
        cuda_ok(
            unsafe {
                cudaMemcpy(
                    destination.as_mut_ptr().cast(),
                    self.pointer,
                    self.bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy(device-to-host)",
        );
    }
}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            cuda_ok(unsafe { cudaFree(self.pointer) }, "cudaFree");
        }
    }
}

/// The 1001 x 1001 three-band `u16` Sentinel-2 fixture decoded by nvTIFF and
/// nvImageCodec into pitched device rasters, then translated by the CUDA
/// affine path.
#[cfg(all(feature = "nvtiff", feature = "nvimagecodec"))]
pub(crate) mod qualification {
    use super::{
        cudaFree, cudaMalloc, cudaMemcpy, cuda_ok, TestStream, CUDA_MEMCPY_DEVICE_TO_HOST,
    };
    use crate::cuda;
    use crate::memory::{Layout, RasterViewMut, Residency};
    use crate::{
        AffinePlan, ComputeBackend, ComputeReceipt, ComputeRoute, DataType, Interpolation,
        WarpOptions,
    };
    use std::ffi::{c_int, c_void};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr;
    use std::sync::Arc;

    pub(crate) const WIDTH: usize = 1001;
    pub(crate) const HEIGHT: usize = 1001;
    pub(crate) const BANDS: usize = 3;
    pub(crate) const ITEM: usize = 2;
    pub(crate) const LOGICAL_BYTES: usize = WIDTH * HEIGHT * BANDS * ITEM;
    pub(crate) const SOURCE_SENTINEL: u8 = 0xcd;
    pub(crate) const DESTINATION_SENTINEL: u8 = 0xa5;
    pub(crate) const STATUS_SENTINEL: u8 = 0xff;
    pub(crate) const VALIDITY_SENTINEL: u8 = 0x5a;
    pub(crate) const GENEROUS_CODEC_CAPACITY: usize = 512 * 1024 * 1024;
    pub(crate) const ALLOCATION_RECORD_CAPACITY: usize = 256;

    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        pub(crate) fn cudaMallocPitch(
            pointer: *mut *mut c_void,
            pitch: *mut usize,
            width: usize,
            height: usize,
        ) -> c_int;
        pub(crate) fn cudaMemsetAsync(
            destination: *mut c_void,
            value: c_int,
            bytes: usize,
            stream: *mut c_void,
        ) -> c_int;
        pub(crate) fn cudaMemset2DAsync(
            destination: *mut c_void,
            pitch: usize,
            value: c_int,
            width: usize,
            height: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    }

    impl TestStream {
        pub(crate) fn synchronize(&self) {
            cuda_ok(
                unsafe { crate::cuda::synchronize(self.0) },
                "cudaStreamSynchronize",
            );
        }
    }

    /// Select device 0 and return its current CUDA context.
    pub(crate) fn device_context() -> usize {
        cuda_ok(unsafe { cudaSetDevice(0) }, "cudaSetDevice");
        let mut context = ptr::null_mut();
        cuda_ok(unsafe { cuCtxGetCurrent(&mut context) }, "cuCtxGetCurrent");
        assert!(!context.is_null());
        context as usize
    }

    /// A device raster of `height` rows of `row_bytes` bytes at `pitch`.
    pub(crate) struct Buffer {
        pub(crate) pointer: *mut c_void,
        pub(crate) bytes: usize,
        pub(crate) pitch: usize,
        pub(crate) row_bytes: usize,
        pub(crate) height: usize,
    }

    impl Buffer {
        /// A `cudaMallocPitch` raster whose pitch exceeds `row_bytes`, so row
        /// padding is observable; `purpose` names it in the assertion.
        pub(crate) fn pitched(row_bytes: usize, height: usize, purpose: &str) -> Self {
            let mut pointer = ptr::null_mut();
            let mut pitch = 0;
            cuda_ok(
                unsafe { cudaMallocPitch(&mut pointer, &mut pitch, row_bytes, height) },
                "cudaMallocPitch",
            );
            assert!(pitch > row_bytes, "{purpose} must be actually pitched");
            Self {
                pointer,
                bytes: pitch * height,
                pitch,
                row_bytes,
                height,
            }
        }

        pub(crate) fn tight(bytes: usize) -> Self {
            let mut pointer = ptr::null_mut();
            cuda_ok(unsafe { cudaMalloc(&mut pointer, bytes) }, "cudaMalloc");
            Self {
                pointer,
                bytes,
                pitch: bytes,
                row_bytes: bytes,
                height: 1,
            }
        }

        /// Fill every pitched byte, padding included, with `sentinel` on `stream`.
        pub(crate) fn reset(&self, sentinel: u8, stream: &TestStream) {
            cuda_ok(
                unsafe {
                    cudaMemset2DAsync(
                        self.pointer,
                        self.pitch,
                        c_int::from(sentinel),
                        self.pitch,
                        self.height,
                        stream.0,
                    )
                },
                "cudaMemset2DAsync",
            );
        }

        pub(crate) fn reset_tight(&self, sentinel: u8, stream: &TestStream) {
            cuda_ok(
                unsafe {
                    cudaMemsetAsync(self.pointer, c_int::from(sentinel), self.bytes, stream.0)
                },
                "cudaMemsetAsync",
            );
        }

        pub(crate) fn copy(&self) -> Vec<u8> {
            let mut output = vec![0_u8; self.bytes];
            cuda_ok(
                unsafe {
                    cudaMemcpy(
                        output.as_mut_ptr().cast(),
                        self.pointer,
                        self.bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "cudaMemcpy(device-to-host validation)",
            );
            output
        }

        /// # Safety
        ///
        /// The view aliases this allocation; no other view of it may be live.
        pub(crate) unsafe fn view(&self) -> RasterViewMut<'_> {
            RasterViewMut::from_raw(
                self.pointer.cast(),
                self.bytes,
                WIDTH,
                HEIGHT,
                BANDS,
                self.pitch,
                BANDS * ITEM,
                ITEM,
                DataType::U16,
                Residency::CudaDevice,
            )
            .unwrap()
        }
    }

    impl Drop for Buffer {
        fn drop(&mut self) {
            cuda_ok(unsafe { cudaFree(self.pointer) }, "cudaFree");
        }
    }

    pub(crate) fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_bgr_10m_1001x1001.tif")
    }

    /// The fixture's band-interleaved native-endian `u16` samples read by an
    /// external GDAL process.
    pub(crate) fn gdal_oracle(path: &Path) -> Vec<u16> {
        let script = concat!(
            "import sys,numpy as np\n",
            "from osgeo import gdal\n",
            "gdal.UseExceptions()\n",
            "array=gdal.Open(sys.argv[1]).ReadAsArray()\n",
            "sys.stdout.buffer.write(np.asarray(array).transpose(1,2,0).astype('<u2',copy=False).tobytes())\n",
        );
        let output = Command::new("/usr/bin/python3")
            .arg("-c")
            .arg(script)
            .arg(path)
            .output()
            .expect("launch external GDAL oracle");
        assert!(
            output.status.success(),
            "GDAL oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.len(), LOGICAL_BYTES);
        output
            .stdout
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    }

    fn unpack(storage: &[u8], pitch: usize) -> Vec<u16> {
        let mut output = Vec::with_capacity(WIDTH * HEIGHT * BANDS);
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                for band in 0..BANDS {
                    let offset = row * pitch + (column * BANDS + band) * ITEM;
                    output.push(u16::from_ne_bytes([storage[offset], storage[offset + 1]]));
                }
            }
        }
        output
    }

    fn require_padding(storage: &[u8], buffer: &Buffer, sentinel: u8, name: &str) {
        for row in 0..buffer.height {
            assert!(
                storage[row * buffer.pitch + buffer.row_bytes..(row + 1) * buffer.pitch]
                    .iter()
                    .all(|byte| *byte == sentinel),
                "{name} row {row} padding changed"
            );
        }
    }

    /// Copy the decoded source, affine destination and status back, check
    /// that neither raster's row padding changed, and return the unpacked
    /// decoded and affine pixels with the raw status bytes.
    pub(crate) fn read_outputs(
        source: &Buffer,
        destination: &Buffer,
        status: &Buffer,
        destination_name: &str,
    ) -> (Vec<u16>, Vec<u16>, Vec<u8>) {
        let source_storage = source.copy();
        let destination_storage = destination.copy();
        let status_storage = status.copy();
        require_padding(
            &source_storage,
            source,
            SOURCE_SENTINEL,
            "codec destination/source",
        );
        require_padding(
            &destination_storage,
            destination,
            DESTINATION_SENTINEL,
            destination_name,
        );
        (
            unpack(&source_storage, source.pitch),
            unpack(&destination_storage, destination.pitch),
            status_storage,
        )
    }

    /// A nearest-neighbour one-pixel translation of the fixture's grid.
    pub(crate) fn compute_plan(context: usize) -> cuda::Prepared {
        let plan = AffinePlan::new(
            WIDTH,
            HEIGHT,
            WIDTH,
            HEIGHT,
            BANDS,
            DataType::U16,
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 0.0,
            },
        )
        .unwrap();
        cuda::Prepared::new(Arc::new(plan), context).unwrap()
    }

    /// Assert the pitched-BIP CUDA route moved no bytes and made no allocation.
    pub(crate) fn assert_compute_receipt(receipt: &ComputeReceipt) {
        assert_eq!(receipt.source_layout, Some(Layout::PitchedBip));
        assert_eq!(receipt.destination_layout, Layout::PitchedBip);
        assert_eq!(receipt.route, ComputeRoute::Bip);
        assert_eq!(receipt.backend, ComputeBackend::CudaU16BipPixelDouble);
        assert_eq!(receipt.logical_bytes, LOGICAL_BYTES);
        assert_eq!(receipt.output_bytes, LOGICAL_BYTES);
        assert_eq!(receipt.copy_bytes, 0);
        assert_eq!(receipt.layout_conversion_bytes, 0);
        assert_eq!(receipt.allocation_count, 0);
        assert_eq!(receipt.allocated_bytes, 0);
        assert_eq!(receipt.host_to_device_transfer_bytes, 0);
        assert_eq!(receipt.device_to_host_transfer_bytes, 0);
        assert_eq!(receipt.device_to_device_transfer_bytes, 0);
    }
}
