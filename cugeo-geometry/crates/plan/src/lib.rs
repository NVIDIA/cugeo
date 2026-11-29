// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! Bind normalized spatial intent to a verified logical plan, using declarations only.
//!
//! No data reader, executor, callback, backend registry or device is reachable from
//! this API. Wire DTOs are untrusted; only [`bind`] and [`restore`] construct plans.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

pub mod arithmetic;
mod binder;
pub mod catalog;
pub mod diagnostic;
pub mod dto;
pub mod evidence;
pub mod functions;
pub mod identity;
mod input_requirements;
mod normalize;
mod plan;
mod properties;
mod semantic;
pub mod srid_catalog;
mod validation;
mod wire;

pub use binder::{bind, BindingOutcome, ExpressionTypes, MissingBinding};
pub use diagnostic::{Diagnostic, DiagnosticCode, DiagnosticSubject};
pub use dto::*;
pub use input_requirements::{derive_input_requirements, InputRequirement, WkbDecode};
pub use plan::*;
pub use wire::{bind_json, restore, restore_json};

pub use identity::{plan_schema_digest, ContentDigest};

pub use properties::property_digest;
