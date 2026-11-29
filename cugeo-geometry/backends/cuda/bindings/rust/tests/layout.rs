// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The compilers' layout of `cugeo/geometry/cuda/api.h` and `cugeo/geometry/cuda/cuda_interop.h` against `raw`:
//! every struct's size and alignment, every field's offset and size and every compared constant's
//! value, for each compiler and language in `VARIANTS`. The build script generates the test and its
//! probe from the headers (`tools/abi_mirrors.py`).
#![cfg(target_pointer_width = "64")]

#[path = "support/header_staging.rs"]
mod header_staging;

include!(concat!(env!("OUT_DIR"), "/cugeo_geometry_cuda_layout.rs"));
