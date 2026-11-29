// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};
use crate::cuda::{Prepared, SourcePixelMap};
use crate::{AffinePlan, DataType, WarpOptions};
use std::ptr;
use std::sync::Arc;

fn upload<T>(output: &DeviceBuffer, values: &[T], stream: &Stream) {
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemcpyAsync(
                output.pointer,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                runtime::CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            )
        },
        "upload independent source-pixel-map input",
    );
}

#[test]
#[ignore = "requires CUDA; shared map native streams, exact samples and output guards"]
fn source_pixel_map_accepts_default_and_caller_streams() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let plan = Arc::new(
        AffinePlan::new(
            1,
            1,
            1,
            1,
            1,
            DataType::U8,
            [0., 1., 0., 0., 0., 1.],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: crate::Interpolation::Nearest,
                source_nodata: None,
                output_fill: 0.0,
            },
        )
        .unwrap(),
    );
    let prepared = Prepared::new(plan, context.raw()).unwrap();
    let source = DeviceBuffer::new(1);
    let destination = DeviceBuffer::new(4);
    let status = DeviceBuffer::new(1);
    let map_status = DeviceBuffer::new(1);
    let coordinate = DeviceBuffer::new(8);
    let source_values = [7u8];
    let initial = [93u8; 4];
    let clear = [0u8];
    let center = [0.5f64];
    upload(&source, &source_values, &stream);
    upload(&destination, &initial, &stream);
    upload(&status, &initial[..1], &stream);
    upload(&map_status, &clear, &stream);
    upload(&coordinate, &center, &stream);
    stream.synchronize();
    let submit = |handle| unsafe {
        prepared.enqueue_coordinate_map_roi(
            source.pointer,
            1,
            1,
            1,
            1,
            1,
            1,
            destination.at(1),
            1,
            1,
            1,
            1,
            1,
            1,
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            status.pointer.cast(),
            1,
            (0, 0),
            Some((0, 0)),
            handle,
            SourcePixelMap {
                completion_event: 0,
                x: coordinate.pointer.cast(),
                x_extent: 8,
                y: coordinate.pointer.cast(),
                y_extent: 8,
                status: map_status.pointer.cast(),
                status_extent: 1,
            },
        )
    };
    for handle in [0, 1, 2, stream.raw()] {
        upload(&destination, &initial, &stream);
        upload(&status, &initial[..1], &stream);
        stream.synchronize();
        let mut execution = submit(handle).unwrap();
        execution.wait().unwrap();
        execution.close_current().unwrap();
        let mut observed = [0u8; 4];
        destination.copy_to(&mut observed);
        assert_eq!(observed, [93, 7, 93, 93], "native stream {handle}");
        let mut observed_status = [93u8];
        status.copy_to(&mut observed_status);
        assert_eq!(observed_status, [0], "native stream {handle}");
    }
}
