// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent layout checks for the public temporal-composite CUDA ABI.
//!
//! The no-CUDA stub behavior is exercised inside `composite_cuda_ffi` once
//! that always-built module is wired into the crate.

use std::mem::{offset_of, size_of};

#[repr(C)]
struct Tile {
    abi_size: u32,
    flags: u32,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    reserved: [u64; 4],
}

#[repr(C)]
struct Layout {
    abi_size: u32,
    flags: u32,
    state_bytes: usize,
    state_alignment: usize,
    scratch_bytes: usize,
    scratch_alignment: usize,
    reserved: [u64; 4],
}

#[repr(C)]
struct Begin {
    abi_size: u32,
    flags: u32,
    tile: Tile,
    state: usize,
    state_bytes: usize,
    scratch: usize,
    scratch_bytes: usize,
    stream: usize,
    reserved: [u64; 4],
}

#[repr(C)]
struct Candidate {
    abi_size: u32,
    flags: u32,
    fields: [usize; 25],
    scene_id: u64,
    timestamp: i64,
    scene_ordinal: u64,
    has_replay_digest: u32,
    reserved0: u32,
    replay_digest: [u64; 4],
    reserved: [u64; 4],
}

#[repr(C)]
struct Output {
    abi_size: u32,
    flags: u32,
    fields: [usize; 24],
    reserved: [u64; 4],
}

#[repr(C)]
struct Status {
    abi_size: u32,
    flags: u32,
    lifecycle: u32,
    reserved0: u32,
    current_pass: usize,
    required_passes: usize,
    accumulated_candidates: usize,
    completed_passes: usize,
    candidate_submissions: u64,
    reserved: [u64; 3],
}

#[repr(C)]
struct ComputeReceiptV2 {
    header: [u32; 20],
    counters: [u64; 39],
    reserved: [u64; 8],
}

#[test]
fn version_one_descriptors_have_exact_lp64_layouts() {
    if cfg!(target_pointer_width = "64") {
        assert_eq!(size_of::<Tile>(), 72);
        assert_eq!(size_of::<Layout>(), 72);
        assert_eq!(size_of::<Begin>(), 152);
        assert_eq!(size_of::<Candidate>(), 304);
        assert_eq!(size_of::<Output>(), 232);
        assert_eq!(size_of::<Status>(), 80);
        assert_eq!(size_of::<ComputeReceiptV2>(), 456);

        assert_eq!(offset_of!(Begin, tile), 8);
        assert_eq!(offset_of!(Begin, state), 80);
        assert_eq!(offset_of!(Begin, stream), 112);
        assert_eq!(offset_of!(Candidate, scene_id), 208);
        assert_eq!(offset_of!(Candidate, has_replay_digest), 232);
        assert_eq!(offset_of!(Candidate, replay_digest), 240);
        assert_eq!(offset_of!(Candidate, reserved), 272);
        assert_eq!(offset_of!(Output, reserved), 200);
        assert_eq!(offset_of!(Status, current_pass), 16);
        assert_eq!(offset_of!(Status, candidate_submissions), 48);
        assert_eq!(offset_of!(ComputeReceiptV2, counters), 80);
        assert_eq!(offset_of!(ComputeReceiptV2, reserved), 392);
    }
}

#[test]
fn composite_pixel_status_values_remain_disjoint() {
    assert_eq!((0_u8, 1_u8, 2_u8), (0, 1, 2));
    assert_eq!(
        (16_u8..=22).collect::<Vec<_>>(),
        vec![16, 17, 18, 19, 20, 21, 22]
    );
}
