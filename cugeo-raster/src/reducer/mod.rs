// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded-memory temporal reducers and their portable host reference.
//!
//! A reducer consumes one aligned candidate tile at a time.  It never retains
//! candidate imagery, so memory is proportional to the output tile rather than
//! `scenes * pixels * bands`.  Multipass reducers retain only a compact replay
//! ledger and verify both scene identity and candidate content before modifying
//! state on a replay pass.

use crate::diagnostics::align_up;
use crate::{DataType, Error, Raster, RasterMut, Result};
use std::collections::HashSet;
use std::sync::Arc;

include!("reducer_spec.rs");
include!("reducer_definition.rs");
include!("reducer_session.rs");
include!("reducer_accumulate.rs");
include!("reducer_output.rs");
include!("reducer_util.rs");

#[cfg(test)]
mod tests {
    use super::*;

    include!("reducer_tests.rs");
}
