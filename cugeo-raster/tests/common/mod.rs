// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixtures shared by cugeo-raster's integration test binaries. Each binary
//! declares `mod common;` and uses the parts it needs.

#![allow(dead_code)]

#[cfg(feature = "cuda")]
pub mod cuda_runtime;
pub mod rpc;
pub mod temp_file;
pub mod tiff_builder;
