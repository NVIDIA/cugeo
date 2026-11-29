// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]
#![deny(unsafe_op_in_unsafe_fn)]

// Lets unit tests include the integration tests' support files, which name
// this crate by its package name.
#[cfg(test)]
extern crate self as cugeo_geometry_execution;

mod batch;
pub mod binding;
pub mod data;
pub mod dataframe;
pub mod engine;
mod error;
pub mod failure;
#[cfg(feature = "cudf-request")]
pub mod file_query;
pub mod fragment;
pub mod framed;
pub mod geoparquet_write;
#[cfg(feature = "cudf-request")]
pub mod grouped_request;
#[cfg(feature = "cudf-request")]
pub mod native_grouped_request;
#[cfg(feature = "cudf-request")]
pub mod native_projection_request;
pub mod planning;
pub mod postgis;
#[cfg(feature = "cudf-request")]
pub mod projection_request;
pub mod query_cli;
pub mod raw_wkb_input;
pub mod source;
mod wkb;

pub use batch::{PointBuilder, Points, ZoneBuilder, Zones};
pub use error::{contain_panic, Error, ErrorKind, Result};
