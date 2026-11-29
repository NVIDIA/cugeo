// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only planning. No reader, loader or device call is reachable from
//! this module.
use serde::Serialize;
pub mod physical;
/// Physical representation of a source field used as a geometry operand.
///
/// WKB is decoded by the file/source adapter before the grouped native
/// operation consumes the canonical geometry value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum GeometrySourceEncoding {
    NativeGeometry,
    Wkb,
}
