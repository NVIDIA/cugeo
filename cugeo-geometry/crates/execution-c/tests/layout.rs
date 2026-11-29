// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The compilers' layout of `cugeo/geometry/fragment.h` and `cugeo/geometry/function.h` against the
//! Rust items: every struct's size and alignment, every field's offset and size and every compared
//! constant's value, for each compiler and language in `VARIANTS`, and the LP64 pins. The build
//! script generates the test, its probe and the pins from the headers (`tools/abi_mirrors.py`).
#![cfg(target_pointer_width = "64")]

include!(concat!(env!("OUT_DIR"), "/fragment_layout.rs"));
