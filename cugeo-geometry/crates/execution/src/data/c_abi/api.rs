// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cugeo-geometry-cudf C ABI of `cugeo/geometry/cudf/api.h`: every constant, status, opaque handle,
//! callback type and descriptor.
//!
//! The build script generates these items from the header (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/cugeo_geometry_cudf_api.rs"));
