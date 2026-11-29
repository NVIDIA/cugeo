// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The C ABI of `cugeo/geometry/cuda/api.h` and `cugeo/geometry/cuda/cuda_interop.h`. Raw pointer calls
//! require the header's contract.
//!
//! The build script generates these items from the headers (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/cugeo_geometry_cuda_raw.rs"));
