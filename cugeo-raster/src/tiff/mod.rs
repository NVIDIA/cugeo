// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native TIFF ownership is split by domain while remaining one private Rust
//! module. Textual inclusion lets the parser, cache, decode, scatter, and
//! evidence paths share private invariants
//! without introducing a policy-bearing abstraction.

include!("model.rs");
include!("destination.rs");
include!("cache.rs");
include!("source.rs");
include!("source_plan.rs");
include!("source_read.rs");
include!("source_sampling.rs");
include!("sample_conversion.rs");
include!("masks.rs");
include!("source_chunks.rs");
include!("parser.rs");
include!("decode.rs");
include!("batch_io.rs");
include!("json.rs");
include!("gds.rs");
include!("writer.rs");
mod writer_masks;
include!("writer_metadata.rs");
mod writer_creation;
pub use writer_creation::{RasterWriteOption, RasterWriteValue};
pub(crate) mod writer_session;
pub use writer_session::{RasterWriteBudget, RasterWriteSession};
mod writer_staging;
include!("writer_plan.rs");
include!("writer_validate.rs");
include!("writer_encode.rs");
include!("writer_ifd.rs");
include!("cog_writer.rs");
include!("jp2_writer.rs");
include!("device_writer.rs");
