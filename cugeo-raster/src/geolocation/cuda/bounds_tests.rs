// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand consumed CUDA boxes; wire/shape checks also run in plain-cuda tests.
use super::{
    bounds::{enqueue_bounds_batch, Batch},
    layout::{arena_bytes, check_wire, BoundsCell, BoundsResult},
};
use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
use crate::cuda::{current_context, ContextIdentity};
use crate::geolocation::{
    cell::{
        bounds::Bounds,
        cell_tests::bounds_tests::{encoded_boxes, model_boxes},
        Cell,
    },
    numeric::{Enclosure, Unresolved},
};
use crate::Error;
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::mem::{size_of, size_of_val};

extern "C" {
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
}
fn batch<'a>(
    cells: &'a DeviceAllocation,
    results: &'a mut DeviceAllocation,
    arena: &'a mut DeviceAllocation,
    count: usize,
    workers: usize,
    capacity: u32,
) -> Batch<'a> {
    Batch {
        cells: cells.pointer.cast(),
        cells_bytes: cells.bytes,
        results: results.pointer.cast(),
        results_bytes: results.bytes,
        arena: arena.pointer.cast(),
        arena_bytes: arena.bytes,
        count,
        workers,
        capacity,
        borrow: PhantomData,
    }
}
fn execute(
    packets: &[BoundsCell],
    workers: usize,
    capacity: u32,
    drop_pending: bool,
) -> Vec<BoundsResult> {
    let stream = TestStream::non_blocking();
    execute_on_stream(packets, workers, capacity, drop_pending, stream.raw())
}

fn execute_on_stream(
    packets: &[BoundsCell],
    workers: usize,
    capacity: u32,
    drop_pending: bool,
    stream: usize,
) -> Vec<BoundsResult> {
    assert!(!packets.is_empty(), "empty arithmetic comparison");
    let input = DeviceAllocation::new(size_of_val(packets));
    let mut output = DeviceAllocation::new(packets.len() * size_of::<BoundsResult>());
    let mut arena = DeviceAllocation::new(arena_bytes(workers).unwrap());
    let mut results = vec![
        BoundsResult {
            bounds: [[f64::NAN; 2]; 2],
            kind: u32::MAX,
            reason: u32::MAX,
            reserved: [u32::MAX; 2]
        };
        packets.len()
    ];
    // SAFETY: all storage is live through the completion and readback, with
    // producer uploads and initialization explicitly ordered on the same stream.
    unsafe {
        cuda_ok(
            cudaMemcpyAsync(
                input.pointer,
                packets.as_ptr().cast(),
                input.bytes,
                1,
                stream as *mut c_void,
            ),
            "upload cells",
        );
        cuda_ok(
            cudaMemcpyAsync(
                output.pointer,
                results.as_ptr().cast(),
                output.bytes,
                1,
                stream as *mut c_void,
            ),
            "initialize result sentinels",
        );
        let mut completion = enqueue_bounds_batch(
            batch(
                &input,
                &mut output,
                &mut arena,
                packets.len(),
                workers,
                capacity,
            ),
            ContextIdentity::capture().unwrap(),
            stream,
        )
        .unwrap();
        if !drop_pending {
            let _ = completion.query().unwrap();
            completion.wait().unwrap();
        }
        drop(completion);
        output.copy_to(std::slice::from_raw_parts_mut(
            results.as_mut_ptr().cast(),
            output.bytes,
        ));
    }
    results
}
fn qualify(cells: &[Cell]) -> Vec<Bounds> {
    let mut packets = Vec::new();
    let mut identities = Vec::new();
    let mut outcomes = Vec::new();
    for (ordinal, cell) in cells.iter().enumerate() {
        match Bounds::input(cell) {
            Ok((nodes, parameters)) => {
                identities.push((ordinal, cell.index));
                packets.push(BoundsCell {
                    nodes,
                    parameters: parameters.map(|p| [p.lo, p.hi]),
                });
                outcomes.push(Bounds::Unresolved(Unresolved::InvalidPrecondition));
            }
            Err(outcome) => outcomes.push(outcome),
        }
    }
    if !packets.is_empty() {
        let results = execute(&packets, packets.len().min(3), 26, packets.len() % 2 == 0);
        assert_eq!(results.len(), identities.len());
        for ((ordinal, index), result) in identities.into_iter().zip(results) {
            assert_eq!(cells[ordinal].index, index);
            outcomes[ordinal] = result.decode().unwrap();
        }
    }
    outcomes
}
#[test]
#[ignore = "requires CUDA device; tools/test-gpu.sh"]
fn encoded_boxes_cuda() {
    check_wire();
    encoded_boxes(qualify);
    model_boxes(qualify);
}

#[test]
#[ignore = "requires CUDA device; tools/test-gpu.sh"]
fn arithmetic_controls_cuda() {
    // Independent dyadic identity: -1 + (1+2^-52)*(1-2^-52) = -2^-104.
    let eps = 2_f64.powi(-52);
    let packet = BoundsCell {
        nodes: [[-1.0, 0.0], [eps, 0.0], [-1.0, 0.0], [eps, 0.0]],
        parameters: [[1.0 - eps; 2], [0.0; 2]],
    };
    let expected = Bounds::Finite([
        Enclosure::new(-2_f64.powi(-104), -2_f64.powi(-104)).unwrap(),
        Enclosure::new(0.0, 0.0).unwrap(),
    ]);
    let mut compared = 0;
    for (count, workers) in [(1, 1), (7, 3), (65, 64), (130, 65)] {
        let results = execute(&vec![packet; count], workers, 26, true);
        assert_eq!(results.len(), count);
        compared += results.len();
        for (index, result) in results.into_iter().enumerate() {
            assert_eq!(
                result.decode().ok(),
                Some(expected),
                "dyadic {count}/{workers} cell {index}"
            );
        }
    }
    let reduced = execute(&[packet], 1, 1, false).remove(0).decode().unwrap();
    assert_eq!(
        reduced,
        Bounds::Unresolved(Unresolved::Capacity),
        "labelled reduced-capacity control"
    );
    // Fraction(0x15555555555555, 2^54)*5 exceeds RN 0x1.aaaaaaaaaaaaap+0.
    // Its upper endpoint is the next double; negation supplies the lower endpoint.
    let b = f64::from_bits(0x3fd5555555555555);
    let outward = f64::from_bits(0x3ffaaaaaaaaaaaab);
    let directed = BoundsCell {
        nodes: [[0.0; 2], [b, -b], [0.0; 2], [b, -b]],
        parameters: [[0.0, 5.0], [0.0; 2]],
    };
    assert_eq!(
        execute(&[directed], 1, 26, false)[0].decode().unwrap(),
        Bounds::Finite([
            Enclosure::new(0.0, outward).unwrap(),
            Enclosure::new(-outward, 0.0).unwrap()
        ]),
        "Fraction directed endpoints; nearest rounds inward on both axes"
    );

    let gain = 1.0 + eps;
    let mut product = BoundsCell {
        nodes: [[0.0; 2], [gain, 0.0], [0.0; 2], [gain, 0.0]],
        parameters: [[0.0, f64::from_bits(0x0010400000000000)], [0.0; 2]],
    };
    // The exact product has an FMA residual 2^-1080, below binary64's least subnormal.
    assert_eq!(
        execute(&[product], 1, 26, false)[0].decode().unwrap(),
        Bounds::Unresolved(Unresolved::Underflow),
        "product dyadic grid underflow"
    );
    product.parameters[0][1] = 2_f64.powi(-970);
    assert_eq!(
        execute(&[product], 1, 26, false)[0].decode().unwrap(),
        Bounds::Finite([
            Enclosure::new(0.0, f64::from_bits(0x0350000000000001)).unwrap(),
            Enclosure::new(0.0, 0.0).unwrap()
        ]),
        "normal product grid boundary at 2^-1022"
    );

    let mut malformed = [packet; 2];
    malformed[0].nodes[0][0] = f64::NAN;
    malformed[1].parameters[0] = [1.0, 0.0];
    for (result, reason) in execute(&malformed, 1, 26, false)
        .into_iter()
        .zip([Unresolved::NonFinite, Unresolved::InvalidPrecondition])
    {
        assert_eq!(
            result.decode().unwrap(),
            Bounds::Unresolved(reason),
            "device reason {reason:?}"
        );
    }
    println!("dyadic cancellation: {compared} boxes; reduced-capacity: 1; directed: 1; product-grid: 2; malformed: 2; multiblock: 130/65");
}

fn metadata() -> Batch<'static> {
    Batch {
        cells: 0x1000 as *const BoundsCell,
        cells_bytes: 96,
        results: 0x2000 as *mut BoundsResult,
        results_bytes: 48,
        arena: 0x3000 as *mut u8,
        arena_bytes: arena_bytes(1).unwrap(),
        count: 1,
        workers: 1,
        capacity: 26,
        borrow: PhantomData,
    }
}
#[test]
fn wire_and_admission() {
    check_wire();
    assert_eq!(arena_bytes(1).unwrap(), 3584);
    for workers in [0, usize::MAX] {
        assert!(matches!(arena_bytes(workers), Err(Error::ResourceLimit(_))));
    }
    metadata().validate().unwrap();
    for capacity in [0, 27] {
        let mut b = metadata();
        b.capacity = capacity;
        assert!(
            matches!(b.validate(), Err(Error::InvalidArgument(_))),
            "accepted capacity {capacity}"
        );
    }
    for change in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
        let mut b = metadata();
        match change {
            0 => b.count = 0,
            1 => b.count = usize::MAX,
            2 => b.workers = 0,
            3 => b.workers = 2,
            4 => b.cells_bytes -= 1,
            5 => b.results_bytes -= 1,
            6 => b.arena_bytes -= 1,
            7 => b.cells = 0x1008 as *const BoundsCell,
            8 => b.arena = 0x3008 as *mut u8,
            9 => b.results = b.cells.cast_mut().cast(),
            10 => b.arena = b.results.cast(),
            _ => b.arena = b.cells.cast_mut().cast(),
        }
        assert!(
            matches!(
                b.validate(),
                Err(Error::Buffer(_) | Error::InvalidArgument(_))
            ),
            "accepted bad span {change}"
        );
    }
    let good = BoundsResult {
        bounds: [[0.0, 1.0]; 2],
        kind: 1,
        reason: 0,
        reserved: [0; 2],
    };
    for reason in [0, 8] {
        let unresolved = BoundsResult {
            bounds: [[0.0; 2]; 2],
            kind: 2,
            reason,
            reserved: [0; 2],
        };
        assert!(
            matches!(unresolved.decode(), Err(Error::Buffer(_))),
            "accepted unresolved reason {reason}"
        );
    }
    for change in 0..8 {
        let mut r = good;
        match change {
            0 => r.kind = 0,
            1 => r.reason = 1,
            2 => r.reserved[0] = 1,
            3 => r.reserved[1] = 1,
            4 => r.bounds[0][0] = f64::NAN,
            5 => r.bounds[1] = [2.0, 1.0],
            6 => {
                r.kind = 2;
                r.reason = 99;
                r.bounds = [[0.0; 2]; 2];
            }
            _ => {
                r.kind = 2;
                r.reason = 5;
            }
        }
        assert!(matches!(r.decode(), Err(Error::Buffer(_))));
    }
}
#[test]
#[ignore = "requires CUDA device; tools/test-gpu.sh"]
fn live_admission_cuda() {
    let stream = TestStream::non_blocking();
    let identity = ContextIdentity::capture().unwrap();
    let constant = BoundsCell {
        nodes: [[2.0, 5.0]; 4],
        parameters: [[0.0, 1.0]; 2],
    };
    for selected in [0, 1, 2] {
        let actual = execute_on_stream(&[constant], 1, 26, false, selected);
        assert_eq!(actual.len(), 1);
        assert_eq!(
            actual[0].decode().unwrap(),
            Bounds::Finite([
                Enclosure::new(2.0, 2.0).unwrap(),
                Enclosure::new(5.0, 5.0).unwrap(),
            ])
        );
    }
    let context = current_context().unwrap();
    unsafe {
        assert_eq!(cuCtxSetCurrent(std::ptr::null_mut()), 0);
    }
    let drift = unsafe { enqueue_bounds_batch(metadata(), identity, stream.raw()) };
    unsafe {
        assert_eq!(cuCtxSetCurrent(context as *mut c_void), 0);
    }
    assert!(matches!(drift, Err(Error::CudaUnavailable(_))));
    // Metadata can overstate a real device allocation's addressable span.
    let input = DeviceAllocation::new(96);
    let mut output = DeviceAllocation::new(96);
    let mut arena = DeviceAllocation::new(3584);
    let mut b = batch(&input, &mut output, &mut arena, 2, 1, 26);
    b.cells_bytes = 192;
    assert!(matches!(
        unsafe { enqueue_bounds_batch(b, identity, stream.raw()) },
        Err(Error::Buffer(_))
    ));
}
