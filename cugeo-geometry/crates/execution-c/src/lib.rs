// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! C binding through which a host engine compiles spatial fragments.
//! The engine declares typed input fields and a point-region join
//! (`include/cugeo/geometry/fragment.h`) or a row-preserving scalar call
//! (`include/cugeo/geometry/function.h`). The binding decodes the C request
//! into `cugeo_geometry_execution::fragment`, which validates, binds and selects it,
//! and returns an owned handle holding the canonical plan and the recipe the
//! engine executes, or a status naming the refusal class.
//! Owns: C request decoding, ABI-misuse detection, statuses and diagnostics.
//! Does not own: validation, binding, capability and limit decisions, SQL
//! parsing, geometry computation, CUDA resources, tables or host transfers.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod abi;
pub mod fragment;
pub mod function;
